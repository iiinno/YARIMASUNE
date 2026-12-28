"""Faster pieces for one decode step of ``small_engine``, with the same arithmetic as the code they replace.

* ``gdn_step``: the ``gdn`` mixer of ``Backbone.step``; everything between its two projections is one Triton launch.
* ``AttnResBank``: ``zonos3.reference.attnres_mix`` over a fixed buffer, in place of the ``torch.cat`` in ``Backbone._run``.
  ``FusedAttnResBank`` computes a mix and the normalization after it in one launch.
* ``GpuSamplerState``: ``sample_rows`` and its repetition window, kept on the device.
* ``grouped_experts``: ``routed.expert_outputs`` of the ASR-56 repository, reading an expert once for all rows that
  chose it. Its sums run in another order, so it agrees to the rounding of bf16 and not bit for bit.
* ``dp4a_grouped_experts``: the same with integer dot products, for GPUs whose matrix units Triton cannot use (T4). The
  weights stay exact and the activations are rounded to int8 in blocks of 16.
* ``block_experts``: the numbers of ``dp4a_grouped_experts`` to the rounding of fp32, with about half the instructions.

Nothing here waits for the device, and every shape is the same at each step, so a step can be captured as a CUDA graph.
"""

from __future__ import annotations

import functools
from typing import Callable, Mapping

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

EOA = 4096
NEVER = EOA + 1  # a column that can never be drawn, so penalizing it changes nothing
WINDOW = 96
PENALTY_CODEBOOKS = 6
MAX_CANDIDATES = 128


# ------------------------------------------------------------------------------------------- GDN
if triton is not None:

    @triton.jit
    def _silu(x):
        return x / (1.0 + tl.exp(-x))

    @triton.jit
    def _softplus(x):
        # log(1 + e) with the rounding of 1 + e divided out, as Triton has no log1p.
        e = tl.exp(tl.minimum(x, 20.0))
        u = 1.0 + e
        log1p = tl.where(u == 1.0, e, tl.log(u) * e / tl.where(u == 1.0, 1.0, u - 1.0))
        return tl.where(x > 20.0, x, log1p)

    @triton.jit
    def _unit(t):
        return t * tl.math.rsqrt(tl.sum(t * t, axis=0) + 1e-6)

    @triton.jit
    def _tap(x, weight, DT: tl.constexpr):
        return (x.to(tl.float32) * tl.load(weight).to(DT).to(tl.float32)).to(DT).to(tl.float32)

    @triton.jit
    def _conv_silu(new, tail, weight, CONV: tl.constexpr, HD: tl.constexpr, DT: tl.constexpr):
        """SiLU of the causal convolution on HD channels, rounded to DT wherever torch rounds; shifts their tail."""
        i = tl.arange(0, HD)
        x1, x2, x3 = tl.load(tail + CONV + i), tl.load(tail + 2 * CONV + i), tl.load(new + i)
        # A loop, because Triton would otherwise compute the convolution again for every row of the state tile.
        total = tl.zeros([HD], tl.float32)
        for t in range(3):
            total += _tap(tl.load(tail + t * CONV + i), weight + i * 4 + t, DT)
        total += _tap(x3, weight + i * 4 + 3, DT)
        tl.debug_barrier()  # no thread may overwrite the tail before all have read it
        tl.store(tail + i, x1)
        tl.store(tail + CONV + i, x2)
        tl.store(tail + 2 * CONV + i, x3)
        return _silu(total.to(DT).to(tl.float32)).to(DT).to(tl.float32)

    @triton.jit
    def _gdn_kernel(
        mixed, conv, a_log, dt_bias, out_weight, state, tail, out,
        HD: tl.constexpr, HEADS: tl.constexpr, GROUP: tl.constexpr, INNER: tl.constexpr, DT: tl.constexpr,
    ):
        """One program per stream and key head. Its GROUP value heads read the same q and k channels, so with a program
        per value head one would shift the tail while another still reads it."""
        VALUE: tl.constexpr = HEADS * HD
        CONV: tl.constexpr = 2 * INNER + VALUE
        b, head = tl.program_id(0), tl.program_id(1)
        i = tl.arange(0, HD)
        mixed += b * (CONV + VALUE + 2 * HEADS)
        tail += b * 3 * CONV
        c = head * HD
        q = _unit(_conv_silu(mixed + c, tail + c, conv + c * 4, CONV, HD, DT))
        c += INNER
        k = _unit(_conv_silu(mixed + c, tail + c, conv + c * 4, CONV, HD, DT))
        for h in range(head * GROUP, (head + 1) * GROUP):
            c = 2 * INNER + h * HD
            v = _conv_silu(mixed + c, tail + c, conv + c * 4, CONV, HD, DT)
            a = tl.load(mixed + CONV + VALUE + h).to(tl.float32)
            beta = tl.load(mixed + CONV + VALUE + HEADS + h).to(tl.float32)
            decay = tl.exp(-tl.exp(tl.load(a_log + h).to(tl.float32))
                           * _softplus(a + tl.load(dt_bias + h).to(tl.float32)))
            tile = state + (b * HEADS + h) * HD * HD + i[:, None] * HD + i[None, :]
            s = tl.load(tile) * decay
            new = (v - tl.sum(s * k[:, None], axis=0)) * (1.0 / (1.0 + tl.exp(-beta)))
            s += k[:, None] * new[None, :]
            tl.store(tile, s)
            o = tl.sum(s * q[:, None], axis=0) * HD ** -0.5
            o = o * tl.math.rsqrt(tl.sum(o * o, axis=0) / HD + 1e-5) * tl.load(out_weight + i).to(tl.float32)
            z = tl.load(mixed + CONV + h * HD + i).to(tl.float32)
            tl.store(out + (b * HEADS + h) * HD + i, (o * _silu(z)).to(DT))


    @triton.jit
    def _gdn_document_kernel(
        mixed, conv, a_log, dt_bias, out_weight, state, tail, out, rows,
        HD: tl.constexpr, HEADS: tl.constexpr, GROUP: tl.constexpr, INNER: tl.constexpr, DT: tl.constexpr,
    ):
        """``_gdn_kernel`` on the rows of one stream, one after another."""
        for t in range(rows):
            _gdn_kernel(mixed + t * (2 * INNER + 2 * HEADS * HD + 2 * HEADS), conv, a_log, dt_bias, out_weight, state, tail,
                        out + t * HEADS * HD, HD, HEADS, GROUP, INNER, DT)
            tl.debug_barrier()  # the next row reads the state and the tail that other threads have just written


def gdn_update_triton(mixed: torch.Tensor, w: Mapping[str, torch.Tensor], state: torch.Tensor,
                      tail: torch.Tensor, document: bool = False) -> torch.Tensor:
    """``gdn_update_torch`` in one launch, which reads and writes the state once. ``document``: the rows of ``mixed``
    follow each other in one stream, and ``state`` and ``tail`` are of that stream."""
    b, heads, hd, _ = state.shape
    inner = (tail.shape[2] - heads * hd) // 2
    args = (mixed, w["conv"], w["A_log"], w["dt_bias"], w["out_weight"], state, tail)
    if not all(t.is_contiguous() for t in args):
        raise ValueError("the GDN kernel reads contiguous tensors only")
    if state.dtype != torch.float32 or tail.dtype != mixed.dtype or w["conv"].shape[1] != 4:
        raise ValueError("the GDN kernel needs an fp32 state, a tail in the dtype of its input and 4 taps")
    if len(mixed) != b and not (document and b == 1):
        raise ValueError(f"{len(mixed)} rows for {b} streams")
    out = mixed.new_empty(len(mixed), heads * hd)
    dtype = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[mixed.dtype]
    sizes = hd, heads, heads * hd // inner, inner, dtype
    if document:
        _gdn_document_kernel[(1, inner // hd)](*args, out, len(mixed), *sizes, num_warps=16)
    else:
        _gdn_kernel[(b, inner // hd)](*args, out, *sizes, num_warps=16)
    return out


def gdn_update_torch(mixed: torch.Tensor, w: Mapping[str, torch.Tensor], state: torch.Tensor,
                     tail: torch.Tensor) -> torch.Tensor:
    """mixed [B, conv + V + 2 HV] (q | k | v | z | a | b) -> gated output [B, V]. In place: state fp32 [B, HV, K, V] and
    tail [B, 3, conv], the last inputs of the convolution, oldest first."""
    b, heads, hd, _ = state.shape
    value, conv_dim = heads * hd, tail.shape[2]
    inner = (conv_dim - value) // 2
    c, z, ab = mixed.split([conv_dim, value, 2 * heads], -1)
    ab = ab.float()
    window = torch.cat((tail, c[:, None]), 1)
    conv = F.silu((window * w["conv"].t().to(window.dtype)).sum(1)).float()
    q, k, v = conv.split([inner, inner, value], -1)

    def unit(t):
        t = t.view(b, -1, hd)
        return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(value // inner, 1)

    q, k, v = unit(q), unit(k), v.view(b, -1, hd)
    decay = (-w["A_log"].float().exp() * F.softplus(ab[:, :heads] + w["dt_bias"].float())).exp()
    state.mul_(decay[..., None, None])
    new = (v - torch.einsum("bhkv,bhk->bhv", state, k)) * ab[:, heads:].sigmoid()[..., None]
    state.add_(k[..., None] * new[..., None, :])
    o = torch.einsum("bhkv,bhk->bhv", state, q) * hd ** -0.5
    o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-5) * w["out_weight"].float()
    tail.copy_(window[:, 1:])
    return (o * F.silu(z.float().view(b, -1, hd))).flatten(1).to(mixed.dtype)


def gdn_step(x: torch.Tensor, w: Mapping[str, torch.Tensor], state: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """One row of every stream through a GDN layer, [B, D] -> [B, D]; ``state`` and ``tail`` are updated in place."""
    if x.is_cuda and triton is None:
        raise ImportError("the GDN kernel needs triton on a GPU")
    update = gdn_update_triton if x.is_cuda else gdn_update_torch
    return F.linear(update(F.linear(x, w["gdn_in"]), w, state, tail), w["wo"])


# ------------------------------------------------------------------------------------------- experts
PAIRS, ROWS, COLUMNS = 32, 32, 128  # one block of the grouped kernels: pairs of a row and an expert, outputs, inputs
PAIRS_T4 = 4

if triton is not None:

    @triton.jit
    def _grouped_mv(
        X, PAIR, START, W, S, G, SCALE, Y, M: tl.constexpr, K: tl.constexpr, FAN: tl.constexpr, GLU: tl.constexpr,
        N: tl.constexpr, R: tl.constexpr, C: tl.constexpr, DT: tl.constexpr,
    ):
        """R outputs of one expert for every pair that chose it. The first matrix (GLU) reads the row of a pair and
        leaves its result in sorted order, where the second finds it; the second writes to the pair itself."""
        e = tl.program_id(1)
        first = tl.program_id(0) * R
        r = e * M + first + tl.arange(0, R)
        n, half, block = tl.arange(0, N), tl.arange(0, C // 2), tl.arange(0, C // 16)
        g = tl.load(G + e) * 0.5  # the codes below are twice their value
        last = tl.load(START + e + 1)
        for at in range(tl.load(START + e), last, N):
            real = at + n < last
            pair = tl.load(PAIR + at + n, real, 0)
            source = pair // FAN if GLU else at + n
            acc = tl.zeros([N, R], tl.float32)
            for c in range(0, K, C):
                byte = tl.load(W + r[:, None] * (K // 2) + c // 2 + half[None, :]).to(tl.int32)
                code = tl.join(byte & 15, byte >> 4).reshape(R, C)
                # Twice 0, 0.5, 1, 1.5, 2, 3, 4, 6 in the digits of one constant.
                twice = (((0xC8643210 - (1 << 32)) >> ((code & 7) * 4)) & 15).to(tl.float32)
                index = tl.load(S + r[:, None] * (K // 16) + c // 16 + block[None, :]).to(tl.int32)
                scale = tl.broadcast_to((tl.load(SCALE + index) * g)[:, :, None], (R, C // 16, 16)).reshape(R, C)
                w = (tl.where(code >= 8, -twice, twice) * scale).to(DT)
                x = tl.load(X + source[:, None] * K + c + tl.arange(0, C)[None, :], real[:, None], 0.0)
                acc += tl.dot(x, tl.trans(w))
            if GLU:
                h, gate = tl.split(acc.to(DT).to(tl.float32).reshape(N, R // 2, 2))
                out = h * _silu(gate).to(DT).to(tl.float32)
                to = Y + (at + n)[:, None] * (M // 2) + first // 2 + tl.arange(0, R // 2)[None, :]
            else:
                out = acc
                to = Y + pair[:, None] * M + first + tl.arange(0, R)[None, :]
            tl.store(to, out.to(DT), real[:, None])

    @triton.jit
    def _prmt(a, b, c):
        """Four bytes of the eight in b:a, picked by the low four digits of c; a digit above 7 repeats the sign instead."""
        return tl.inline_asm_elementwise("prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit
    def _dp4a(a, b, c):
        return tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit
    def _int8_codes(p):
        """The four e2m1 codes in the low 16 bits of p as four int8, twice their value. Code 8, a negative zero, would
        carry into the next byte: ``refuse_negative_zeros``."""
        size = _prmt(0x03020100, 0x0C080604, p & 0x7777)
        negative = _prmt(-0x7F7F7F80, -0x7F7F7F80, p) & 0x01010101
        return (size ^ (negative * 255)) + negative

    @triton.jit
    def _int8_blocks(x):
        """x [rows, blocks, 16] fp32 -> int8 and the scale of every block, its largest number over 127."""
        peak = tl.max(tl.abs(x), axis=2)
        x = x * tl.where(peak > 1e-30, 127.0 / peak, 0.0)[:, :, None]
        return tl.floor(x + 0.5).to(tl.int8), peak / 127.0

    @triton.jit
    def _quantize_rows(X, Q, SCALE, K: tl.constexpr, C: tl.constexpr):
        """Columns C of a row, in one program."""
        at = tl.program_id(0) * K + tl.program_id(1) * C
        i, block = tl.arange(0, C), tl.arange(0, C // 16)
        q, scale = _int8_blocks(tl.load(X + at + i).to(tl.float32).reshape(1, C // 16, 16))
        tl.store(Q + at + i, q.reshape(C))
        tl.store(SCALE + at // 16 + block, scale.reshape(C // 16))

    @triton.jit
    def _dp4a_mv(
        X, XS, PAIR, START, W, S, G, SCALE, Y, YS, M: tl.constexpr, K: tl.constexpr, FAN: tl.constexpr, GLU: tl.constexpr,
        N: tl.constexpr, R: tl.constexpr, C: tl.constexpr, DT: tl.constexpr,
    ):
        """``_grouped_mv`` on rows of int8, four to an int32 in X, with their scales in XS. The first matrix (GLU) leaves
        its result in the same form in Y and YS."""
        e = tl.program_id(1)
        first = tl.program_id(0) * R
        r = e * M + first + tl.arange(0, R)
        n, block = tl.arange(0, N), tl.arange(0, C // 16)
        g = tl.load(G + e) * 0.5  # the codes are twice their value
        last = tl.load(START + e + 1)
        for at in range(tl.load(START + e), last, N):
            real = at + n < last
            pair = tl.load(PAIR + at + n, real, 0)
            source = pair // FAN if GLU else at + n
            acc = tl.zeros([N, R], tl.float32)
            for c in range(0, K, C):
                p = tl.load(W + r[:, None] * (K // 8) + c // 8 + tl.arange(0, C // 8)[None, :])
                x = tl.load(X + source[:, None] * (K // 4) + c // 4 + tl.arange(0, C // 4)[None, :], real[:, None], 0)
                # The four words of a block one after another, so that no sum crosses threads.
                p01, p23 = tl.split(p.reshape(R, C // 16, 2))
                x02, x13 = tl.split(x.reshape(N, C // 16, 2, 2))
                x0, x2 = tl.split(x02)
                x1, x3 = tl.split(x13)
                total = _dp4a(x0[:, None, :], _int8_codes(p01)[None, :, :], 0)
                total = _dp4a(x1[:, None, :], _int8_codes(p01 >> 16)[None, :, :], total)
                total = _dp4a(x2[:, None, :], _int8_codes(p23)[None, :, :], total)
                total = _dp4a(x3[:, None, :], _int8_codes(p23 >> 16)[None, :, :], total)
                scale = tl.load(SCALE + tl.load(S + r[:, None] * (K // 16) + c // 16 + block[None, :]).to(tl.int32)) * g
                xs = tl.load(XS + source[:, None] * (K // 16) + c // 16 + block[None, :], real[:, None], 0.0)
                acc += tl.sum(total.to(tl.float32) * (xs[:, None, :] * scale[None, :, :]), axis=2)
            if GLU:
                h, gate = tl.split(acc.reshape(N, R // 2, 2))
                q, scale = _int8_blocks((h * _silu(gate)).reshape(N, R // 32, 16))
                to = (at + n)[:, None] * (M // 2) + first // 2
                tl.store(Y + to + tl.arange(0, R // 2)[None, :], q.reshape(N, R // 2), real[:, None])
                tl.store(YS + to // 16 + tl.arange(0, R // 32)[None, :], scale, real[:, None])
            else:
                tl.store(Y + pair[:, None] * M + first + tl.arange(0, R)[None, :], acc.to(DT), real[:, None])

    # The kernels of ``block_experts`` keep activations in blocks of 24 bytes, so that one address finds all of a block:
    #   16 int8 | their scale times 2**100, fp32 | START_OF_SUM - 12 * (sum of the 16), int32
    # A code is decoded to twice its value plus 12, which is never negative, so the two halves of the table join without a
    # carry and a negative zero is a zero. The last word of the block takes the 12 out again: a sum that begins there is,
    # read as fp32, START_OF_SUM plus the exact sum, and no conversion from int32 is needed.

    @triton.jit
    def _shifted_codes(p):
        """The four e2m1 codes in the low 16 bits of p as four bytes, 12 plus twice their value."""
        positive = _prmt(0x0F0E0D0C, 0x18141210, p)  # 0 where the code is negative
        return positive | _prmt(0x090A0B0C, 0x00040608, p ^ 0x8888)

    @triton.jit
    def _to_blocks(x):
        """x [rows, blocks, 16] fp32 -> the three parts of every block. The int8 are those of ``_int8_blocks``."""
        peak = tl.max(tl.abs(x), axis=2)
        x = x * tl.where(peak > 1e-30, 127.0 / peak, 0.0)[:, :, None]
        q = tl.floor(x + 0.5).to(tl.int32)
        return q.to(tl.int8), peak / 127.0 * 2.0**100, 0x4B400000 - 12 * tl.sum(q, axis=2)

    @triton.jit
    def _store_blocks(x, at, Y, mask):
        """Blocks x [rows, blocks, 16] to the places ``at`` [rows, blocks] of a buffer."""
        q, scale, start = _to_blocks(x)
        tl.store(Y + at[:, :, None] * 24 + tl.arange(0, 16)[None, None, :], q, mask[:, :, None])
        words = Y.to(tl.pointer_type(tl.int32)) + at * 6
        tl.store(words + 4, scale.to(tl.int32, bitcast=True), mask)
        tl.store(words + 5, start, mask)

    @triton.jit
    def _rows_to_blocks(X, Y, K: tl.constexpr, C: tl.constexpr):
        """Columns C of a row, in one program."""
        at = tl.program_id(0) * K + tl.program_id(1) * C
        x = tl.load(X + at + tl.arange(0, C)).to(tl.float32).reshape(1, C // 16, 16)
        block = (at // 16 + tl.arange(0, C // 16))[None, :]
        _store_blocks(x, block, Y, block >= 0)

    @triton.jit
    def _order_pairs(IDS, PAIR, EXPERT, SIZE, pairs, experts, N: tl.constexpr, C: tl.constexpr):
        """One program per pair of a row and an expert finds its place among the pairs sorted by expert, and leaves there
        its number, its expert and how many pairs a group has that begins there: up to N of one expert, else 0."""
        i = tl.program_id(0)
        mine = tl.load(IDS + i).to(tl.int32)
        below, same, before = 0, 0, 0
        for c in range(0, pairs, C):
            at = c + tl.arange(0, C)
            ids = tl.load(IDS + at, at < pairs, 0x7FFFFFFF).to(tl.int32)
            below += tl.sum((ids < mine).to(tl.int32), axis=0)
            same += tl.sum((ids == mine).to(tl.int32), axis=0)
            before += tl.sum(((ids == mine) & (at < i)).to(tl.int32), axis=0)
        place = below + before
        tl.store(PAIR + place, i)
        tl.store(EXPERT + place, mine)
        tl.store(SIZE + place, tl.where((before % N == 0) & (mine < experts), tl.minimum(same - before, N), 0))

    @triton.jit
    def _block_group(
        size, X, PAIR, EXPERT, W, S, G, Y, M: tl.constexpr, K: tl.constexpr, FAN: tl.constexpr, GLU: tl.constexpr,
        N: tl.constexpr, R: tl.constexpr, C: tl.constexpr, DT: tl.constexpr,
    ):
        """R outputs of one expert for ``size`` <= N pairs."""
        j, first = tl.program_id(1), tl.program_id(0) * R
        n, r, block = tl.arange(0, N), first + tl.arange(0, R), tl.arange(0, C // 16)
        at = j + tl.minimum(n, size - 1)  # a place without a pair computes the last one again, which costs no mask
        pair = tl.load(PAIR + at)
        source = pair // FAN if GLU else at
        e = tl.load(EXPERT + j)
        weights = (e * M + r[:, None]) * (K // 16) + block[None, :]
        # Without the axis of R, threads would load the words in another order than they need them and exchange them.
        x_at = X + tl.broadcast_to((source[:, None, None] * (K // 16) + block[None, None, :]) * 3, (N, R, C // 16))
        acc = tl.zeros([N, R, C // 16], tl.float32)  # summed over the blocks once, at the end
        for c in range(0, K // 16, C // 16):
            p = tl.load(W + weights + c)
            x01, x23, last = tl.load(x_at + c * 3), tl.load(x_at + c * 3 + 1), tl.load(x_at + c * 3 + 2)
            total = (last >> 32).to(tl.int32)
            total = _dp4a(x01.to(tl.int32), _shifted_codes(p.to(tl.int32))[None, :, :], total)
            total = _dp4a((x01 >> 32).to(tl.int32), _shifted_codes((p >> 16).to(tl.int32))[None, :, :], total)
            total = _dp4a(x23.to(tl.int32), _shifted_codes((p >> 32).to(tl.int32))[None, :, :], total)
            total = _dp4a((x23 >> 32).to(tl.int32), _shifted_codes((p >> 48).to(tl.int32))[None, :, :], total)
            # The bits of a float8 e4m3 in the place of those of an fp32 are its value times 2**-120, subnormals too.
            scale = ((tl.load(S + weights + c).to(tl.int32) << 20) & 0x7F00000).to(tl.float32, bitcast=True)
            scale = last.to(tl.int32).to(tl.float32, bitcast=True) * scale[None, :, :]
            acc += (total.to(tl.float32, bitcast=True) - 12582912.0) * scale
        out = tl.sum(acc, axis=2) * (tl.load(G + e) * 2.0**19)  # 2**20, halved because the codes were doubled
        real = (n < size)[:, None]
        if GLU:
            h, gate = tl.split(out.reshape(N, R // 2, 2))
            to = (j + n)[:, None] * (M // 32) + first // 32 + tl.arange(0, R // 32)[None, :]
            _store_blocks((h * _silu(gate)).reshape(N, R // 32, 16), to, Y, real)
        else:
            tl.store(Y + pair[:, None] * M + r[None, :], out.to(DT), real)

    @triton.jit
    def _block_mv(
        X, PAIR, EXPERT, SIZE, W, S, G, Y, M: tl.constexpr, K: tl.constexpr, FAN: tl.constexpr, GLU: tl.constexpr,
        N: tl.constexpr, R: tl.constexpr, C: tl.constexpr, DT: tl.constexpr,
    ):
        """``_dp4a_mv`` for the group that begins at a place, if one does, without the work for pairs it does not have."""
        size = tl.load(SIZE + tl.program_id(1))
        if size == 0:
            return
        if size == 1:
            _block_group(size, X, PAIR, EXPERT, W, S, G, Y, M, K, FAN, GLU, 1, R, C, DT)
        elif size == 2:
            _block_group(size, X, PAIR, EXPERT, W, S, G, Y, M, K, FAN, GLU, 2, R, C, DT)
        else:
            _block_group(size, X, PAIR, EXPERT, W, S, G, Y, M, K, FAN, GLU, N, R, C, DT)


@functools.lru_cache(maxsize=4)
def _scales(device: torch.device) -> torch.Tensor:
    """Every float8 e4m3 value by its byte: Triton cannot load the type itself before sm_89."""
    return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(device)


def _dtype_of(w: Mapping[str, torch.Tensor], x: torch.Tensor):
    """The Triton type of ``x``, if the kernels that compute an expert once for several rows can read it and ``w``."""
    dtype = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}.get(x.dtype)
    experts, m, half = w["w13.packed"].shape
    dim = x.shape[1]
    if dtype is None or 2 * half != dim or dim % COLUMNS or (m // 2) % COLUMNS:
        raise ValueError(f"the grouped kernels read bf16 or fp16 rows whose widths are multiples of {COLUMNS}, not {x.dtype} {dim} {m // 2}")
    return dtype


def _by_expert(w: Mapping[str, torch.Tensor], x: torch.Tensor, ids: torch.Tensor):
    """The Triton type of ``x``, the pairs of a row and an expert in the order of the experts, and where each begins."""
    dtype, experts = _dtype_of(w, x), len(w["w13.packed"])
    chosen, pair = ids.flatten().sort(stable=True)
    return dtype, pair, torch.searchsorted(chosen, torch.arange(experts + 1, device=x.device))


def grouped_experts(w: Mapping[str, torch.Tensor], x: torch.Tensor, ids: torch.Tensor, num_warps: int = 4,
                    pairs: int = PAIRS) -> torch.Tensor:
    """NVFP4 experts ``ids`` [N, k] of the rows ``x`` [N, D] -> [N, k, D], computed in the dtype of ``x``, bf16 or fp16.
    ``pairs`` of a row and an expert share a block: ``PAIRS`` fills the matrix units of an L4, ``PAIRS_T4`` the registers
    of a T4, where a larger block spills."""
    dtype, pair, start = _by_expert(w, x, ids)
    (n, dim), count = x.shape, ids.numel()
    experts, m, _ = w["w13.packed"].shape

    def matvec(name, v, rows, columns, out, glu):
        parts = (w[f"{name}.packed"], w[f"{name}.block_scale"].view(torch.uint8), w[f"{name}.global_scale"])
        _grouped_mv[(rows // ROWS, experts)](
            v, pair, start, *parts, _scales(x.device), out, rows, columns, count // n, glu, pairs, ROWS, COLUMNS, dtype,
            num_warps=num_warps)
        return out

    hidden = matvec("w13", x.contiguous(), m, dim, x.new_empty(count, m // 2), True)
    return matvec("w2", hidden, dim, m // 2, x.new_empty(count, dim), False).view(n, -1, dim)


def refuse_negative_zeros(w: Mapping[str, torch.Tensor]) -> None:
    """Call once for every layer that ``dp4a_grouped_experts`` will read, when it is loaded: this waits for the device."""
    for name in ("w13.packed", "w2.packed"):
        for part in w[name].split(16):  # a whole layer of masks would not fit next to the model
            if bool((((part & 15) == 8) | ((part >> 4) == 8)).any()):
                raise ValueError(f"{name} holds a negative zero (code 8), which dp4a_grouped_experts would decode wrongly")


def dp4a_grouped_experts(w: Mapping[str, torch.Tensor], x: torch.Tensor, ids: torch.Tensor, num_warps: int = 4,
                         pairs: int = PAIRS_T4) -> torch.Tensor:
    """``grouped_experts`` with exact int8 weights and with activations rounded to int8 in blocks of 16. The weights must
    have passed ``refuse_negative_zeros``. A pair whose id is the number of experts is not computed and gives zeros."""
    dtype, pair, start = _by_expert(w, x, ids)
    (n, dim), count = x.shape, ids.numel()
    experts, m, _ = w["w13.packed"].shape

    def int8_rows(rows, columns):
        return (torch.empty(rows, columns, dtype=torch.int8, device=x.device),
                torch.empty(rows, columns // 16, dtype=torch.float32, device=x.device))

    def matvec(name, v, rows, columns, out, glu):
        parts = (w[f"{name}.packed"].view(torch.int32), w[f"{name}.block_scale"].view(torch.uint8), w[f"{name}.global_scale"])
        _dp4a_mv[(rows // ROWS, experts)](
            v[0].view(torch.int32), v[1], pair, start, *parts, _scales(x.device), *out, rows, columns, count // n, glu,
            pairs, ROWS, COLUMNS, dtype, num_warps=num_warps)
        return out

    given = int8_rows(n, dim)
    _quantize_rows[(n, dim // COLUMNS)](x.contiguous(), *given, dim, COLUMNS, num_warps=1)
    hidden = matvec("w13", given, m, dim, int8_rows(count, m // 2), True)
    return matvec("w2", hidden, dim, m // 2, (x.new_zeros(count, dim), None), False)[0].view(n, -1, dim)


def block_experts(w: Mapping[str, torch.Tensor], x: torch.Tensor, ids: torch.Tensor, num_warps: int = 8,
                  pairs: int = PAIRS_T4, tile: int = ROWS) -> torch.Tensor:
    """``dp4a_grouped_experts``, faster. Negative zeros are read as zeros. A pair whose id is the number of experts is not
    computed and gives zeros."""
    dtype = _dtype_of(w, x)
    (n, dim), count = x.shape, ids.numel()
    experts, m, _ = w["w13.packed"].shape
    pair, expert, size = torch.empty(3, count, dtype=torch.int32, device=x.device)
    _order_pairs[(count,)](ids.contiguous(), pair, expert, size, count, experts, pairs, COLUMNS, num_warps=1)

    def blocks(rows, columns):
        return torch.empty(rows, columns // 16 * 24, dtype=torch.int8, device=x.device)

    def matvec(name, v, rows, columns, out, glu):
        parts = (w[f"{name}.packed"].view(torch.int64), w[f"{name}.block_scale"].view(torch.uint8), w[f"{name}.global_scale"])
        _block_mv[(rows // tile, count)](
            v.view(torch.int64), pair, expert, size, *parts, out, rows, columns, count // n, glu, pairs, tile, COLUMNS, dtype,
            num_warps=num_warps)
        return out

    given = blocks(n, dim)
    _rows_to_blocks[(n, dim // COLUMNS)](x.contiguous(), given, dim, COLUMNS, num_warps=1)
    hidden = matvec("w13", given, m, dim, blocks(count, m // 2), True)
    return matvec("w2", hidden, dim, m // 2, x.new_zeros(count, dim), False).view(n, -1, dim)


INTEGER_EXPERTS = dp4a_grouped_experts, block_experts  # they skip the pairs whose id is the number of experts


def group_large_batches(pairwise: Callable, min_rows: int = 2) -> Callable:
    """``grouped_experts`` from ``min_rows`` rows on; below that, and for other formats than NVFP4, ``pairwise``."""
    def experts(w, x, ids):
        return (grouped_experts if len(x) >= min_rows and "w13.packed" in w else pairwise)(w, x, ids)

    return experts


# ------------------------------------------------------------------------------------------- AttnRes
class AttnResBank:
    """Finished blocks [blocks, N, D] and one more slot for the block in progress. A finished block is normalized once,
    not at every later mix."""

    def __init__(self, blocks: int, rows: int, dim: int, eps: float, device, dtype: torch.dtype):
        self.src = torch.empty(blocks + 1, rows, dim, device=device, dtype=dtype)
        self.normed = torch.empty_like(self.src)
        self.eps, self.done = eps, 0

    def reset(self) -> None:
        """Before the first layer of every step."""
        self.done = 0

    def pick(self, rows: torch.Tensor) -> None:
        """Shrink the bank to ``len(rows)`` active streams between steps (zero-copy; each block slice stays contiguous)."""
        n = int(rows.shape[0])
        self.src = self.src[:, :n]
        self.normed = self.normed[:, :n]

    def _write(self, x: torch.Tensor) -> None:
        self.src[self.done].copy_(x)
        self.normed[self.done].copy_(F.rms_norm(x, (x.shape[-1],), eps=self.eps))

    def receive(self, done: int) -> torch.Tensor:
        """Go on where another bank stopped: ``src`` has its ``done`` finished blocks and, behind them, the block in
        progress, which is returned."""
        self.reset()
        for block in self.src[:done]:  # one by one as in ``push``: a GPU may add up several at once in another order
            self.push(block.clone())
        return self.src[done].clone()

    def push(self, x: torch.Tensor) -> None:
        """Keep ``x`` as a finished block."""
        self._write(x)
        self.done += 1

    def mix(self, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """``attnres_mix(finished blocks, partial, query, eps)``."""
        self._write(partial)
        src, normed = self.src[:self.done + 1], self.normed[:self.done + 1]
        weight = torch.sum(normed * query, dim=-1, dtype=torch.float32).softmax(0).to(src.dtype)
        return torch.sum(src * weight.unsqueeze(-1), dim=0)

    def mix_normed(self, partial: torch.Tensor, query: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``mix``, normalized for the layer that reads it."""
        return F.rms_norm(self.mix(partial, query), (partial.shape[-1],), weight, eps=self.eps)


if triton is not None:

    @triton.jit
    def _mix_normed(SRC, INVERSE, X, Q, W, Y, n_src, n_inverse, dim, done, eps, B: tl.constexpr, D: tl.constexpr):
        """One stream, in one program that has all of its row in registers."""
        n, d, b = tl.program_id(0), tl.arange(0, D), tl.arange(0, B)
        real, finished = d < dim, b < done
        q = tl.load(Q + d, real, 0.0).to(tl.float32)
        x = tl.load(X + n * dim + d, real, 0.0).to(tl.float32)
        score = tl.where(b == done, tl.sum(x * q), 0.0)
        for i in range(0, done):
            score = tl.where(b == i, tl.sum(tl.load(SRC + i * n_src + n * dim + d, real, 0.0).to(tl.float32) * q), score)
        inverse = tl.where(finished, tl.load(INVERSE + b * n_inverse + n, finished, 0.0), tl.math.rsqrt(tl.sum(x * x) / dim + eps))
        score = tl.where(b <= done, score * inverse, -float("inf"))
        share = tl.exp(score - tl.max(score))
        share = share / tl.sum(share)
        y = x * tl.sum(tl.where(b == done, share, 0.0))
        for i in range(0, done):
            y += tl.load(SRC + i * n_src + n * dim + d, real, 0.0).to(tl.float32) * tl.sum(tl.where(b == i, share, 0.0))
        y = y * tl.math.rsqrt(tl.sum(y * y) / dim + eps) * tl.load(W + d, real, 0.0).to(tl.float32)
        tl.store(Y + n * dim + d, y.to(Y.dtype.element_ty), real)


class FusedAttnResBank(AttnResBank):
    """``AttnResBank`` whose ``mix_normed`` is one launch instead of a dozen, and rounds nothing between its steps.
    ``normed`` has 1 / rms of every row in place of the row."""

    def __init__(self, blocks: int, rows: int, dim: int, eps: float, device, dtype: torch.dtype):
        self.src = torch.empty(blocks + 1, rows, dim, device=device, dtype=dtype)
        self.normed = torch.empty(blocks + 1, rows, device=device)
        self.eps, self.done = eps, 0

    def _write(self, x: torch.Tensor) -> None:
        self.src[self.done].copy_(x)
        self.normed[self.done].copy_((x.float().square().mean(-1) + self.eps).rsqrt())

    def mix(self, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("only mix_normed")

    def mix_normed(self, partial: torch.Tensor, query: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x, out = partial.contiguous(), torch.empty_like(partial, memory_format=torch.contiguous_format)
        rows, dim = x.shape
        sizes = {"B": _power_of_two(len(self.src)), "D": _power_of_two(dim)}
        _mix_normed[(rows,)](self.src, self.normed, x, query, weight, out, self.src.stride(0), self.normed.stride(0), dim, self.done,
                             self.eps, **sizes, num_warps=8)
        return out


def make_attnres_bank(blocks: int, rows: int, dim: int, eps: float, device, dtype: torch.dtype) -> AttnResBank:
    """Return ``FusedAttnResBank`` on CUDA when Triton is available, otherwise ``AttnResBank``."""
    kind = FusedAttnResBank if (triton is not None and torch.device(device).type == "cuda") else AttnResBank
    return kind(blocks, rows, dim, eps, device, dtype)


def _power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


# ------------------------------------------------------------------------------------------- sampling
class GpuSamplerState:
    """``sample_rows`` with the last 96 rows of every stream in a ring. The penalty asks only whether a code is in the
    window, so the order inside the ring does not matter."""

    def __init__(self, streams: int, sampling, device, codebooks: int = 10, vocab: int = EOA + 2):
        self.penalty = float(sampling.repetition_penalty)
        self.temperature = max(float(sampling.temperature), 1e-8)
        self.top_p = float(sampling.top_p)
        k = MAX_CANDIDATES if sampling.top_k <= 0 else min(int(sampling.top_k), MAX_CANDIDATES)
        self.rank = torch.arange(MAX_CANDIDATES, device=device)
        self.cut = self.rank >= k
        self.recent = torch.full((streams, PENALTY_CODEBOOKS, WINDOW), NEVER, device=device)
        self.slot = torch.zeros(1, dtype=torch.long, device=device)  # on the device: a CUDA graph would freeze an int
        self.seen = torch.zeros(streams, codebooks, vocab, dtype=torch.bool, device=device)

    def pick(self, rows: torch.Tensor) -> None:
        """Keep these streams only. Changes the shapes, so it belongs between steps and not inside a CUDA graph."""
        self.recent, self.seen = self.recent[rows], self.seen[rows]

    def reset(self, row: int) -> None:
        """Forget what a stream drew: another one takes its place."""
        self.recent[row] = NEVER

    def sample(self, x: torch.Tensor, u: torch.Tensor, force: torch.Tensor, allow_eoa: torch.Tensor) -> torch.Tensor:
        """Logits [B, 10, V]; u, force (-1 = free) and allow_eoa [B, 10] -> codes [B, 10], which join the window."""
        x = x.clone()
        x[..., NEVER:] = -torch.inf
        x[..., EOA].masked_fill_(~allow_eoa, -torch.inf)
        self.seen.zero_()
        self.seen[:, :PENALTY_CODEBOOKS].scatter_(2, self.recent, True)
        x = torch.where(self.seen, torch.where(x > 0, x / self.penalty, x * self.penalty), x)
        # A stable sort and not topk: bf16 logits tie often, and topk orders ties differently.
        values, indices = torch.sort(x / self.temperature, dim=-1, descending=True, stable=True)
        values, indices = values[..., :MAX_CANDIDATES], indices[..., :MAX_CANDIDATES]
        probs = values.masked_fill(self.cut, -torch.inf).softmax(-1)
        probs = probs.masked_fill(probs.cumsum(-1) - probs > self.top_p, 0.0)
        hit = (probs.cumsum(-1) > (u * probs.sum(-1))[..., None]) & (probs > 0)
        first = torch.where(hit, self.rank, MAX_CANDIDATES).amin(-1)
        last = torch.where(probs > 0, self.rank, -1).amax(-1)
        drawn = indices.gather(-1, torch.where(first < MAX_CANDIDATES, first, last)[..., None])[..., 0]
        codes = torch.where(force >= 0, force, drawn)
        kept = codes[:, :PENALTY_CODEBOOKS]
        self.recent.index_copy_(2, self.slot, kept.where(kept < EOA, NEVER)[..., None])
        self.slot.add_(1).remainder_(WINDOW)
        return codes


def default_experts(device: str | torch.device = "cuda", grouped: bool | None = None) -> Callable:
    """Self-contained NVFP4 MoE expert dispatcher with zero external kernel repos.

    * sm_80+ (Ampere/Ada/Hopper, bf16 tensor cores): ``grouped_experts``
    * sm_75 (Turing / T4, int8 dp4a): ``block_experts``
    * Non-NVFP4 weights or CPU: falls back to ``base.torch_experts``.
    """
    from .base import torch_experts

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        major = torch.cuda.get_device_capability(dev)[0]
        if grouped is None:
            grouped = major >= 8
        nvfp4_fn = grouped_experts if grouped else block_experts
    else:
        nvfp4_fn = torch_experts

    def _dispatch(w: Mapping[str, torch.Tensor], x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if "w13.packed" in w and x.is_cuda:
            return nvfp4_fn(w, x, ids)
        return torch_experts(w, x, ids)

    return _dispatch
