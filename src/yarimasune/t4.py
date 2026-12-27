"""YARIMASUNE on the two T4 of a free Kaggle machine: 144 experts per layer on average, 32 takes at once.

* The first 24 layers and the embeddings are on the first GPU, the others, the head and the decoder on the second. The
  cut is where a block of ``AttnResBank`` begins, so only finished blocks and one row per stream go across.
* A T4 multiplies fp16 matrices ten times faster than bf16. The residual would overflow in fp16, so it is kept divided
  by ``DIVIDE``: what is added to it is divided before it is rounded, and the norms that read it get an epsilon divided
  by the square. In exact arithmetic nothing changes.
* The experts are computed by ``yarimasune.kernels.block_experts``, without the rows whose take has ended.
* Two micro-batches (``Lane``) take turns: one is in the second half of the layers while the other is in the first.
  One thread starts everything, and the only thing it ever waits for is the codes of the lane whose turn it is.

    eng = T4Engine.load(weights, keep_indices=compute_nonuniform_keep(masses, avg_k=144))
    takes = eng.generate_fast([Take(text, eng.learned_voice(rows), seed), ...])
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
from itertools import islice
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import torch
from torch.nn import functional as F

from . import base as se
from . import engine as ye
from . import kernels as yk

DEVICES = "cuda:0", "cuda:1"
DIVIDE = 64  # the largest residual of the model is near 95,636, fp16 ends at 65,504
EMBEDDINGS = "emb.audio0", "emb.audio1", "emb.text"
TABLES = *EMBEDDINGS, "head.audio", "queries", "out_norm"
DENSE = "attn_norm", "ffn_norm", "gdn_in", "attn_in", "wo", "ffn_in", "ffn_out", "latent_up"  # in the dtype of the model


DECODE_FRAMES = 512  # frames of a run of the decoder's trunk, with the padding: about 8 takes; 16 are slower than 4
# dB between a take decoded with the trunk in bf16 and in fp16, below which fp16 is not used. It finds a trunk that fp16
# cannot hold, no more: a higher limit would blame fp16 for the error of bf16. Of 32 takes, bf16 was 34 dB from fp32 in the
# median and 21 at worst, fp16 53 and 39.
DECODER_SDR = 15.0
PIECE = 32 << 20  # bytes of a pinned buffer that a file is read into


def on(device):
    """Triton starts its kernels on the current device."""
    return torch.cuda.device(device) if torch.device(device).type == "cuda" else contextlib.nullcontext()


class WeightFile:
    """A safetensors file whose tensors are read into pinned memory and sent to ``device`` from there, while the next
    piece is being read. ``safe_open`` maps the file: a page fault for every 4 KB, then a copy, then a copy of the driver.
    For one thread."""

    TYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn,
             "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8, "I8": torch.int8, "BOOL": torch.bool}

    def __init__(self, path: Path, device):
        self.file, self.device = open(path, "rb", buffering=0), torch.device(device)
        size = int.from_bytes(self.file.read(8), "little")
        self.tensors = {k: v for k, v in json.loads(self.file.read(size)).items() if k != "__metadata__"}
        self.start = 8 + size
        pinned = self.device.type == "cuda"
        self.pieces = deque((torch.empty(PIECE, dtype=torch.uint8, pin_memory=pinned), None) for _ in range(3 if pinned else 1))
        self.used = 0

    def __enter__(self) -> WeightFile:
        return self

    def __exit__(self, *error) -> None:
        for _, sent in self.pieces:
            if sent is not None:
                sent.synchronize()
        self.file.close()

    def _next_piece(self) -> None:
        piece, _ = self.pieces.popleft()
        self.pieces.append((piece, torch.cuda.current_stream(self.device).record_event() if self.device.type == "cuda" else None))
        if self.pieces[0][1] is not None:
            self.pieces[0][1].synchronize()
        self.used = 0

    def _send(self, at: int, to: torch.Tensor) -> None:
        """The bytes of the file from ``at`` on to the bytes ``to``."""
        done = 0
        while done < len(to):
            if self.used == PIECE:
                self._next_piece()
            part = self.pieces[0][0][self.used: self.used + len(to) - done]
            got = os.preadv(self.file.fileno(), [part.numpy()], self.start + at + done)
            if not got:
                raise EOFError(f"{self.file.name} ends inside a tensor")
            to[done: done + got].copy_(part[:got], non_blocking=True)
            self.used, done = self.used + got, done + got

    def read(self, name: str, keep: np.ndarray | None = None) -> torch.Tensor:
        """A tensor, or its rows ``keep`` (sorted); rows that follow each other are read at once."""
        info = self.tensors[name]
        (begin, end), (rows, *shape) = info["data_offsets"], info["shape"] or [1]
        runs = [(0, rows)] if keep is None else [
            (int(run[0]), len(run)) for run in np.split(keep, np.flatnonzero(np.diff(keep) != 1) + 1)]
        out = torch.empty(sum(n for _, n in runs), *shape, dtype=self.TYPES[info["dtype"]], device=self.device)
        flat, size, done = out.flatten().view(torch.uint8), (end - begin) // rows, 0
        for first, n in runs:
            self._send(begin + first * size, flat[done: done + n * size])
            done += n * size
        return out if info["shape"] else out[0]


def gdn_document(cfg, x, w, state, tail):
    """``reference.gdn_layer`` in one launch instead of a dozen for every row."""
    if state is None:
        state = x.new_zeros(cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_head_dim, dtype=torch.float32)
        tail = x.new_zeros(3, cfg.gdn_conv_dim)
    state = state.transpose(1, 2)[None].clone(memory_format=torch.contiguous_format)  # updated in place
    tail = tail[None].clone(memory_format=torch.contiguous_format)
    y = yk.gdn_update_triton(F.linear(x, w["gdn_in"]), w, state, tail, document=True)
    return F.linear(y, w["wo"]), state[0].transpose(1, 2), tail[0]


class Half(ye.YarimasuneBackbone):
    """Layers ``first`` to ``last`` of the model on one device. The first half reads tokens and gives the finished blocks
    and the block in progress, [blocks + 1, N, D]. The second goes on from those and gives hidden rows [N, D]."""

    def __init__(self, cfg, first: int, layers: Iterable[Mapping[str, torch.Tensor]], tables: Mapping[str, torch.Tensor],
                 experts: Callable, device, dtype: torch.dtype, divide: int):
        from zonos3 import reference

        if not cfg.starts_block(first):
            raise ValueError(f"layer {first} is inside a block")
        self.ref, self.cfg, self.experts, self.device, self.dtype, self.divide = reference, cfg, experts, device, dtype, divide
        self.eps = cfg.norm_eps / divide**2
        self.keep = self.mass = self.seen = None
        self.moe_layers = [l for l in range(cfg.n_layers) if cfg.is_moe(l)]
        self.layers = {l: self._place(w) for l, w in enumerate(layers, first)}
        self.first, self.last = first, first + len(self.layers)
        self.inherited, self.blocks = (sum(map(cfg.starts_block, range(l))) for l in (first, self.last))
        names = (EMBEDDINGS if first == 0 else ()) + (("head.audio",) if self.last == cfg.n_layers else ())
        self.w = {name: tables[name].to(device, dtype) for name in names}
        self.queries, self.out_norm = (tables[name].to(device, dtype) for name in ("queries", "out_norm"))
        self.rope = reference.rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta, device=device)

    def _place(self, w: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        w = {k: v.to(self.device, self.dtype if k in DENSE else v.dtype) for k, v in w.items()}
        if "out_weight" in w:  # the last fp32 factor of a GDN layer's output
            w["out_weight"] = w["out_weight"] / self.divide
        if "w13.packed" in w and self.experts is yk.dp4a_grouped_experts:
            yk.refuse_negative_zeros(w)
        return w

    def new_bank(self, rows: int) -> yk.AttnResBank:
        kind = yk.FusedAttnResBank if torch.device(self.device).type == "cuda" else yk.AttnResBank
        return kind(self.blocks, rows, self.cfg.dim, self.eps, self.device, self.dtype)

    # What goes into the residual, divided before it is rounded.
    def _qkv(self, x, w, positions):
        q, k, v, gate = super()._qkv(x, w, positions)
        return q, k, v, gate / self.divide

    def _dense(self, x, w):
        h = F.linear(x, w["ffn_in"])
        h = h[:, 0::2].float() * F.silu(h[:, 1::2]).float() / self.divide
        return F.linear(h.to(x.dtype), w["ffn_out"])

    def _moe(self, x, w, l, alive=None):
        raw, ids, score = self._route(x, w, l)
        if alive is not None and self.experts in yk.INTEGER_EXPERTS:
            ids = ids.where(alive[:, None], len(w["router_bias"]))
        y = self.experts(w, raw[:, :self.cfg.routed_dim].contiguous(), ids)
        y = (score[..., None] * y.float()).sum(1) / self.divide
        return F.linear(y.to(x.dtype), w["latent_up"])

    def gdn_layer(self, x, w, state, tail):
        return gdn_document(self.cfg, x, w, state, tail) if x.is_cuda else super().gdn_layer(x, w, state, tail)

    def _embed(self, tokens):
        """The second half has no tokens: its rows are the blocks of the first, [N, blocks + 1, D]."""
        return tokens if self.first else super()._embed(tokens)

    def _look(self, x, alive) -> None:
        """Note the largest number and the count of NaN and infinity in the residual of the rows that somebody reads."""
        if self.seen is not None:
            x = x if alive is None else x.where(alive[:, None], 0)
            self.seen[0].copy_(torch.fmax(self.seen[0], x.abs().amax().float()))
            self.seen[1].add_((~x.isfinite()).sum())

    def _walk(self, h, bank, gdn, attn, alive=None):
        """The layers over rows in ``bank``. ``h``: the embedded rows; the second half finds its rows in the bank."""
        cfg = self.cfg
        if self.first:
            x = bank.receive(self.inherited)
        else:
            bank.reset()
            x = self.ref._rms(h, cfg.norm_eps) / self.divide
        for l, w in self.layers.items():
            u = bank.mix_normed(x, self.queries[2 * l], w["attn_norm"])
            a = gdn(u, w, l) if cfg.is_gdn(l) else attn(u, w, l)
            if cfg.starts_block(l):
                bank.push(x)
                h = a
            else:
                h = x + a
            self._look(h, alive)
            u = bank.mix_normed(h, self.queries[2 * l + 1], w["ffn_norm"])
            x = h + (self._moe(u, w, l, alive) if cfg.is_moe(l) else self._dense(u, w))
            self._look(x, alive)
        if self.last < cfg.n_layers:
            bank.src[bank.done].copy_(x)
            return bank.src[:bank.done + 1]
        return bank.mix_normed(x, self.queries[2 * cfg.n_layers], self.out_norm)

    def _run(self, h, gdn, attn):
        """For ``prefill``."""
        bank = self.new_bank(len(h))
        if self.first:
            bank.src[:self.inherited + 1].copy_(h.transpose(0, 1))
        return self._walk(h, bank, gdn, attn)

    def step(self, tokens, cache: se.Cache, bank, rows, positions, alive) -> torch.Tensor:
        """The next row of every stream. Safe for a CUDA graph, as ``step_fast``."""
        mask = (positions[None] <= cache.length[:, None])[:, None, None]
        return self._walk(
            None if self.first else self._embed(tokens), bank,
            lambda u, w, l: yk.gdn_step(u, w, *cache.gdn[l]),
            lambda u, w, l: self.attend(u, w, cache.kv[l], cache.length, rows, mask), alive)


def divisor(dtype: torch.dtype) -> int:
    return DIVIDE if dtype == torch.float16 else 1


class SplitBackbone:
    """What a ``SmallEngine`` needs of a backbone, out of two halves. ``layers`` is read once, a layer at a time."""

    hybrid_pool = None

    def __init__(self, cfg, layers: Iterable[Mapping[str, torch.Tensor]], tables: Mapping[str, torch.Tensor],
                 experts: Callable = yk.block_experts, devices=DEVICES, dtype: torch.dtype = torch.float16,
                 divide: int | None = None):
        layers, cut = iter(layers), cfg.n_layers // 2
        divide = divide or divisor(dtype)
        self._join([Half(cfg, first, part, tables, experts, device, dtype, divide)
                    for first, part, device in ((0, islice(layers, cut), devices[0]), (cut, layers, devices[1]))])

    @classmethod
    def of(cls, halves: list[Half]) -> SplitBackbone:
        lm = cls.__new__(cls)
        lm._join(halves)
        return lm

    def _join(self, halves: list[Half]) -> None:
        self.halves, front = halves, halves[0]
        self.cfg, self.dtype, self.device = front.cfg, front.dtype, front.device
        cuda = [torch.device(half.device) for half in halves if torch.device(half.device).type == "cuda"]
        self.copiers = [torch.cuda.Stream(d) for d in cuda] if len(set(cuda)) == 2 else []
        # One for all graphs of a device: PyTorch keeps a workspace for every stream that has multiplied matrices.
        self.capture_streams = [torch.cuda.Stream(d) for d in cuda]

    @property
    def layers(self) -> list[dict[str, torch.Tensor]]:
        return [w for half in self.halves for w in half.layers.values()]

    @property
    def experts(self) -> Callable:
        return self.halves[0].experts

    @experts.setter
    def experts(self, kernel: Callable) -> None:
        for half in self.halves:
            half.experts = kernel
            if kernel is yk.dp4a_grouped_experts:
                for w in half.layers.values():
                    if "w13.packed" in w:
                        yk.refuse_negative_zeros(w)

    def recast(self, dtype: torch.dtype) -> SplitBackbone:
        """The same model in another dtype. It shares the experts with this one."""
        front, back = self.halves
        layers = (w | {"out_weight": w["out_weight"] * front.divide} if "out_weight" in w else w for w in self.layers)
        tables = {"queries": back.queries, "out_norm": back.out_norm, **front.w, **back.w}
        return SplitBackbone(self.cfg, layers, tables, self.experts, [half.device for half in self.halves], dtype)

    def _embed(self, tokens):
        return self.halves[0]._embed(tokens)

    def audio_logits(self, hidden):
        return self.halves[1].audio_logits(hidden)

    def prefill(self, tokens, ctx_rows=(), past: se.Cache | None = None):
        front, back = self.halves
        with on(front.device):
            blocks, a = front.prefill(tokens, ctx_rows, past)
        with on(back.device):
            hidden, b = back.prefill(blocks.transpose(0, 1).contiguous(), (), past)
        return hidden, se.Cache(a.gdn | b.gdn, a.kv | b.kv, a.length)

    def carry(self, blocks: torch.Tensor, to: torch.Tensor) -> None:
        """Copy to the second GPU without either GPU waiting for more than it has to. PyTorch makes the streams of a copy
        between GPUs wait for each other, so the copy has streams of its own."""
        if not self.copiers:
            to.copy_(blocks)
            return
        (first, second), (out, into) = (half.device for half in self.halves), self.copiers
        out.wait_event(torch.cuda.current_stream(first).record_event())
        with torch.cuda.stream(into), torch.cuda.stream(out):
            to.copy_(blocks, non_blocking=True)
        torch.cuda.current_stream(second).wait_event(into.record_event())

    def wait(self) -> None:
        for half in self.halves:
            if torch.device(half.device).type == "cuda":
                torch.cuda.synchronize(half.device)

    def watch(self, watching: bool = True) -> None:
        """Look at the residual of every layer from now on (``seen``), at some cost. A step that is a CUDA graph already
        goes on as it was captured."""
        for half in self.halves:
            half.seen = torch.zeros(2, device=half.device) if watching else None

    def seen(self) -> dict[str, float]:
        largest, not_finite = zip(*(half.seen.tolist() for half in self.halves))
        return {"largest_residual": max(largest), "not_finite": int(sum(not_finite))}


def parts_of(lm: SplitBackbone, cache: se.Cache) -> list[se.Cache]:
    """``cache`` by halves, with the length where it will be read."""
    return [se.Cache(*({l: pair for l, pair in layers.items() if l in half.layers} for layers in (cache.gdn, cache.kv)),
                     cache.length.to(half.device)) for half in lm.halves]


class Upload:
    """A tensor that the host writes and a GPU reads. The copy takes its place among the GPU's work, and the host goes on.
    It may write again when the GPU has done what was started after the copy."""

    def __init__(self, blank: torch.Tensor, device):
        self.there = blank.to(device, copy=True)
        self.here = blank.pin_memory() if self.there.is_cuda else blank

    def send(self, values: torch.Tensor) -> None:
        self.here.copy_(values)
        self.there.copy_(self.here, non_blocking=True)


class Lane:
    """A micro-batch: its rows on both devices, at addresses that never change, and the takes that have them.

    ``states``: for a prompt, the hidden row after it and its cache on the host, one part for each half."""

    def __init__(self, lm: SplitBackbone, rows: int, room: int, like: list[se.Cache], sampling, pools: list | None):
        self.lm, self.runs, self.free = lm, [], list(range(rows))
        front, back = lm.halves
        self.caches = [ye.blank_cache(part, rows, room) for part in like]
        self.banks = [half.new_bank(rows) for half in lm.halves]
        self.across = [bank.src[:back.inherited + 1] for bank in self.banks]
        self.hidden = torch.zeros(rows, lm.cfg.dim, device=back.device, dtype=lm.dtype)
        self.sampler = yk.GpuSamplerState(rows, sampling, device=back.device, codebooks=lm.cfg.n_codebooks)

        books = lm.cfg.n_codebooks
        self.tokens = Upload(torch.zeros(rows, books + 1, dtype=torch.long), front.device)
        self.alive = [Upload(torch.zeros(rows, dtype=torch.bool), half.device) for half in lm.halves]
        self.draws = Upload(torch.zeros(rows, books), back.device)
        self.force = Upload(torch.zeros(rows, books, dtype=torch.long), back.device)
        self.allow = Upload(torch.zeros(rows, books, dtype=torch.bool), back.device)
        self.owner = Upload(torch.zeros(rows, dtype=torch.long), back.device)
        self.weight = Upload(torch.zeros(rows, books), back.device)
        self.temp_scale = Upload(torch.ones(rows, books), back.device)
        self._base_temp = float(sampling.temperature)
        self.codes = torch.zeros(rows, books, dtype=torch.long, pin_memory=self.hidden.is_cuda)
        self.arrived = None

        self.steps = [self._stepper(half, *parts, room) for half, *parts in zip(lm.halves, self.caches, self.banks, self.alive)]
        if pools:
            self.steps = [ye.StepGraph(step, pool=pool, stream=stream)
                          for step, pool, stream in zip(self.steps, pools, lm.capture_streams)]

    def _stepper(self, half: Half, cache: se.Cache, bank, alive: Upload, room: int) -> Callable[[], None]:
        order, positions = (torch.arange(n, device=half.device) for n in (len(cache.length), room))

        def step() -> None:
            """Leaves its result in ``bank`` or in ``hidden``: the graphs of a device share the memory for the rest."""
            out = half.step(self.tokens.there, cache, bank, order, positions, alive.there)
            if half.first:
                self.hidden.copy_(out)
            cache.length.add_(1).clamp_(max=room - 1)

        return step

    def advance(self, tokens: torch.Tensor, alive: torch.Tensor) -> None:
        """Start a step of all rows; ``hidden`` will hold its result."""
        front, back = self.lm.halves
        with on(front.device):
            self.tokens.send(tokens)
            self.alive[0].send(alive)
            self.steps[0]()
        self.lm.carry(*self.across)
        with on(back.device):
            self.alive[1].send(alive)
            self.steps[1]()

    def fill(self, waiting: deque, states: dict) -> None:
        """Give the free rows to the takes in line."""
        while waiting and len(waiting[0].streams) <= len(self.free):
            run = waiting.popleft()
            run.rows = [self.free.pop(0) for _ in run.streams]
            for row, (key, _) in zip(run.rows, run.streams):
                hidden, parts = states[key]
                self.hidden[row].copy_(hidden)
                for cache, part in zip(self.caches, parts):
                    ye.seat(cache, row, part)
            self.sampler.reset(run.rows[0])
            self.runs.append(run)

    def draw(self) -> None:
        """Start sampling from ``hidden``; the codes arrive on the host by themselves."""
        rows, books = self.codes.shape
        inputs = [ye.IDLE] * rows
        owner = list(range(rows))
        weight = [[0.0] * books for _ in range(rows)]
        temp_scale = [[1.0] * books for _ in range(rows)]
        for run in self.runs:
            inputs[run.rows[0]] = run.draws.next()[:10], *run.program.audio_controls()
            for row, (_, share) in zip(run.rows, run.streams):
                owner[row] = run.rows[0]
                weight[row] = list(share) if isinstance(share, (tuple, list)) else [float(share)] * books
            if run.cb_temp is not None:
                temp_scale[run.rows[0]] = [self._base_temp / float(t) for t in run.cb_temp]
        draws, force, allow = zip(*inputs)
        device = self.lm.halves[1].device
        with on(device):
            for upload, values in (
                (self.draws, torch.tensor(draws)),
                (self.force, torch.stack(force)),
                (self.allow, torch.stack(allow)),
                (self.owner, torch.tensor(owner)),
                (self.weight, torch.tensor(weight, dtype=torch.float32)),
                (self.temp_scale, torch.tensor(temp_scale, dtype=torch.float32)),
            ):
                upload.send(values)
            logits = self.lm.audio_logits(self.hidden).float() * self.weight.there[:, :, None]
            logits = torch.zeros_like(logits).index_add_(0, self.owner.there, logits)
            logits = logits * self.temp_scale.there[:, :, None]
            codes = self.sampler.sample(logits, self.draws.there, self.force.there, self.allow.there)
            self.codes.copy_(codes, non_blocking=True)
            self.arrived = torch.cuda.current_stream(device).record_event() if codes.is_cuda else None

    def hear(self) -> tuple[list, torch.Tensor, torch.Tensor]:
        """Wait for the codes -> the takes that end with them, and what ``advance`` needs for the others."""
        if self.arrived is not None:
            self.arrived.synchronize()
        tokens = torch.zeros(len(self.codes), self.codes.shape[1] + 1, dtype=torch.long)
        alive = torch.zeros(len(tokens), dtype=torch.bool)
        ended, still = [], []
        for run in self.runs:
            following = run.hear(self.codes[run.rows[0]])
            if following is None:
                ended.append(run)
                self.free += run.rows
            else:
                tokens[run.rows], alive[run.rows] = following, True
                still.append(run)
        self.runs = still
        return ended, tokens, alive


def cast_trunk(model, dtype: torch.dtype) -> None:
    """The matrices of a ZAC-1 decoder, the Transformer stages and the ConvNeXt blocks of the head, in ``dtype``. The
    quantizers, the spectrum with its ``exp``, the inverse STFT and the resampler are in fp32 and stay there."""
    model.transformer_stages.to(dtype)
    model.head.blocks.to(dtype)


@torch.inference_mode()
def decode_together(decoder, codes: list[torch.Tensor], frames: int = DECODE_FRAMES) -> list[torch.Tensor]:
    """Waveforms of takes [T, 10]. Takes of similar length, up to ``frames`` with their padding, share a run of the
    decoder's trunk, which is causal: what is behind the end of a take changes nothing before it. The head looks a little
    ahead, so it gets every take alone and without padding."""
    batches: list[list[int]] = []
    for i in sorted(range(len(codes)), key=lambda i: -len(codes[i])):
        if not batches or (len(batches[-1]) + 1) * len(codes[batches[-1][0]]) > frames:
            batches.append([])
        batches[-1].append(i)
    waves: list = [None] * len(codes)
    for batch in batches:
        padded = torch.nn.utils.rnn.pad_sequence([codes[i].long() for i in batch], batch_first=True)
        hidden = decoder.model.decode_trunk(padded.transpose(1, 2).to(decoder.device))
        width = hidden.shape[-1] // padded.shape[1]
        for i, states in zip(batch, hidden):
            waves[i] = (decoder.model.synthesize(states[None, :, :width * len(codes[i])]) * decoder.headroom_gain)[0].float().cpu()
    return waves


def sdr(reference: torch.Tensor, wave: torch.Tensor) -> float:
    """Signal to distortion in dB; not a number, or minus infinity, for a wave that is not finite."""
    reference, wave = reference.double(), wave.double()
    return float(10 * torch.log10(reference.square().sum() / (reference - wave).square().sum()))


class T4Engine(ye.YarimasuneEngine):
    """``YarimasuneEngine`` over a ``SplitBackbone``. ``generate_fast`` works as there, but its rows are in two lanes and
    a batch keeps its size to the end."""

    @classmethod
    def load(cls, artifact: str | Path, keep_indices: list[np.ndarray] | None = None, experts: Callable = yk.block_experts,
             devices=DEVICES, dtype: torch.dtype = torch.float16) -> T4Engine:
        """Both GPUs are filled at the same time, each by a thread with files of its own."""
        from zonos3.config import ModelConfig
        from zonos3.tokenizer import SuperBPE

        artifact = Path(artifact)
        cfg = ModelConfig.from_params(json.loads((artifact / "config.json").read_text())["model"])
        moe = [l for l in range(cfg.n_layers) if cfg.is_moe(l)]
        keeps = dict(zip(moe, keep_indices or [None] * len(moe), strict=True))
        cut = cfg.n_layers // 2

        def half(first: int, last: int, device) -> Half:
            with on(device), WeightFile(artifact / "lm_dense.safetensors", device) as dense, \
                 WeightFile(artifact / "lm_experts_nvfp4.safetensors", device) as packed:
                def get(name, keep=None):
                    return dense.read(name) if name in dense.tensors else packed.read(name, keep)

                layers = (ye.read_layer(get, dense.tensors | packed.tensors, cfg, l, keeps.get(l), dtype, device)
                          for l in range(first, last))
                tables = {name: get(name) for name in TABLES if name not in (EMBEDDINGS if first else ("head.audio",))}
                return Half(cfg, first, layers, tables, experts, device, dtype, divisor(dtype))

        with ThreadPoolExecutor(2) as pool:
            halves = list(pool.map(half, (0, cut), (cut, cfg.n_layers), devices))
        return cls(artifact, SplitBackbone.of(halves), SuperBPE.load(artifact / "tokenizer.json"), device=devices[0])

    def _load_decoder(self, codes: torch.Tensor) -> None:
        """The decoder on the second GPU. A T4 has no units for bf16, so the trunk moves to fp16, if ``codes`` then sound
        as they do in the bf16 of the file; ``decoder_sdr`` tells how near it came."""
        from zonos3.codec.codec import Decoder

        device = self.lm.halves[1].device
        self.decoder = Decoder.load(self.artifact, device)
        if torch.cuda.get_device_capability(device)[0] < 8:
            wanted = decode_together(self.decoder, [codes])[0]
            cast_trunk(self.decoder.model, torch.float16)
            self.decoder_sdr = sdr(wanted, decode_together(self.decoder, [codes])[0])
            if not self.decoder_sdr >= DECODER_SDR:
                print("the decoder stays in bf16: in fp16 a take is", self.decoder_sdr, "dB from it", flush=True)
                self.decoder = Decoder.load(self.artifact, device)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.decode_many([codes])[0] if self._can_graph() else super().decode(codes)

    def decode_many(self, codes_list: list[torch.Tensor], release_decoder: bool = False) -> list[torch.Tensor]:
        if not self._can_graph():  # on a CPU, one by one in the dtype of the file
            return super().decode_many(codes_list, release_decoder)
        spoken = [codes for codes in codes_list if len(codes)]
        with on(self.lm.halves[1].device):
            if spoken and self.decoder is None:
                self._load_decoder(spoken[0])
            waves = iter(decode_together(self.decoder, spoken))
        if release_decoder:
            self._free("decoder")
        return [next(waves) if len(codes) else torch.zeros(2940) for codes in codes_list]

    @torch.inference_mode()
    def _generate(self, takes, left, rows, sampling, use_cuda_graph, done) -> None:
        from zonos3.sampling import AUDIO_DEFAULT

        lm = self.lm
        runs, states = self._prepare(takes, left, park=True)
        widest = max(len(run.streams) for run in runs)
        room = max(int(states[key][1].length[0]) + run.program.max_rows + 2 for run in runs for key, _ in run.streams)
        states = {key: (hidden, parts_of(lm, cache)) for key, (hidden, cache) in states.items()}
        lanes, size = (1, rows) if rows < 2 * widest else (2, widest * -(-rows // (2 * widest)))
        graph = self._can_graph() and use_cuda_graph is not False
        pools = [torch.cuda.graph_pool_handle() for _ in lm.halves] if graph else None
        like = next(iter(states.values()))[1]
        lanes = [Lane(lm, size, room, like, sampling or AUDIO_DEFAULT, pools) for _ in range(lanes)]
        waiting = deque(runs)
        try:
            while waiting or any(lane.runs for lane in lanes):
                for lane in lanes:
                    if lane.runs:
                        ended, tokens, alive = lane.hear()
                        done.update((run.index, run.result()) for run in ended)
                        if lane.runs:
                            lane.advance(tokens, alive)
                    lane.fill(waiting, states)
                    needed = {key for run in waiting for key, _ in run.streams}
                    for key in states.keys() - needed:
                        del states[key]
                    if lane.runs:
                        lane.draw()
        finally:
            lm.wait()  # nothing may still read what is freed now
            for lane in lanes:
                lane.steps.clear()  # they hold the lane that holds them
