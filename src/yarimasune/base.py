"""Base ZONOS3-Small engine for non-Hopper CUDA GPUs (T4, L4, RTX 16-24 GB, A100).

Prompts, programs, sampling, and codec reuse the official Zyphra/ZONOS3-Small PyTorch modules (Apache-2.0).
The backbone runs with per-stream KV/GDN caches for batched decoding, while routed experts stay in 4-bit NVFP4
and execute via YARIMASUNE's self-contained Triton kernels (``yarimasune.kernels``).

A take can carry a negative ``twin`` prompt for classifier-free guidance (CFG), and ``keep`` restricts routing
to a per-layer subset of experts.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import importlib.util
import json
from collections import ChainMap
from collections.abc import Mapping
from pathlib import Path
import sys
import types
from typing import Any, Callable, Iterable, NamedTuple
from unittest.mock import MagicMock

import torch
from torch.nn import functional as F

HOPPER_PACKAGES = ("cutlass", "quack", "flash_attn", "cuda", "tvm_ffi")
# The official code picks a Hopper kernel for any CUDA device in these files, and for Hopper only everywhere else.
ANY_GPU, HOPPER = "if residual.is_cuda:", "if residual.is_cuda and torch.cuda.get_device_capability(residual.device)[0] == 9:"
ANY_GPU_FILES = ("encoder_norm_kernels.py", "teacher_norm_kernels.py")


def _no_kernel(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("a Hopper kernel was called on another GPU")


class _Stub(types.ModuleType):
    __path__: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        # Without these two a kernel call would go through and leave its output uninitialized.
        return {"jit_cache": functools.cache, "compile": _no_kernel}.get(name) or MagicMock()


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in HOPPER_PACKAGES:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        pass


def use_official_source(path: str | Path) -> None:
    """Import ``zonos3`` from the checkout ``path``, on a GPU that is not Hopper: the kernels' packages are stubs that
    refuse to run, and the two files that would call them on any GPU are corrected in place."""
    for name in ANY_GPU_FILES:
        file = Path(path) / "zonos3/codec/kernels" / name
        source = file.read_text()
        if HOPPER not in source:
            if source.count(ANY_GPU) != 1:
                raise RuntimeError(f"{file} is not the version this engine knows")
            file.write_text(source.replace(ANY_GPU, HOPPER))
    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _StubFinder())
    sys.path.insert(0, str(path))


def torch_experts(w: dict[str, torch.Tensor], x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch oracle for MoE experts over unquantized or quantized weights: [N, k, routed_dim]."""
    from zonos3.reference import expert_weights

    a, b = (expert_weights(w, name, x.dtype) for name in ("w13", "w2"))
    h = torch.einsum("nkhr,nr->nkh", a[ids], x)
    return torch.einsum("nkrh,nkh->nkr", b[ids], h[..., 0::2] * F.silu(h[..., 1::2]))


class Cache(NamedTuple):
    """Streams [B]. gdn: layer -> (state fp32 [B, HV, K, V], tail [B, 3, conv]); kv: layer -> (k, v) [B, Hkv, L, hd]."""

    gdn: dict[int, tuple[torch.Tensor, torch.Tensor]]
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]]
    length: torch.Tensor

    def pick(self, rows: torch.Tensor) -> Cache:
        def take(d):
            return {l: tuple(t[rows] for t in pair) for l, pair in d.items()}

        return Cache(take(self.gdn), take(self.kv), self.length[rows])


def stack(caches: list[Cache], room: int) -> Cache:
    """One batch out of several, with space for ``room`` more rows in every stream."""
    size = max(int(c.length.max()) for c in caches) + room

    def pad(t):
        return F.pad(t, (0, 0, 0, size - t.shape[2]))

    gdn = {l: tuple(torch.cat([c.gdn[l][i] for c in caches]) for i in (0, 1)) for l in caches[0].gdn}
    kv = {l: tuple(torch.cat([pad(c.kv[l][i]) for c in caches]) for i in (0, 1)) for l in caches[0].kv}
    return Cache(gdn, kv, torch.cat([c.length for c in caches]))


class OnDisk(Mapping):
    """Tensors of a safetensors file, read each time they are asked for."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self.file = safe_open(str(path), framework="pt", device="cpu")
        self.names = frozenset(self.file.keys())

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return self.file.get_tensor(name)

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


def waiting_place(device, room: int = 2 * 2**30) -> str:
    """Where the next layer's experts can wait: another GPU while one has space, then main memory."""
    for i in range(torch.cuda.device_count()):
        if i != (torch.device(device).index or 0) and torch.cuda.mem_get_info(i)[0] > room:
            return f"cuda:{i}"
    return "cpu"


class Streamed(dict):
    """A layer whose experts wait outside the GPU that computes and are copied there each time they are read. Worth it
    when many rows go through a layer at once: training, or dozens of takes in one batch."""

    def __init__(self, layer: dict[str, torch.Tensor], source: Callable, device):
        place = waiting_place(device)
        waiting = {k: source(k).to(place) for k in layer if k.startswith(("w13", "w2"))}
        if place == "cpu" and torch.cuda.is_available():
            waiting = {k: v.pin_memory() for k, v in waiting.items()}
        super().__init__(layer | waiting)
        self.device = device

    def __getitem__(self, name):
        return super().__getitem__(name).to(self.device, non_blocking=True)


class Backbone:
    def __init__(self, cfg, weights, experts: Callable, device="cuda", dtype=torch.bfloat16, stream=False):
        from zonos3 import reference

        self.ref, self.cfg, self.experts, self.device, self.dtype = reference, cfg, experts, device, dtype
        self.w = weights
        self.layers = []
        for l in range(cfg.n_layers):
            layer = reference._layer_weights(weights.__getitem__, weights, cfg, l, device, dtype)
            self.layers.append(Streamed(layer, lambda k, l=l: weights[f"l{l}.{k}"], device) if stream else layer)
        self.rope = reference.rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta, device=device)
        self.queries = weights["queries"].to(device, dtype)
        self.out_norm = weights["out_norm"].to(device, dtype)
        self.keep: torch.Tensor | None = None  # bool [moe layers, experts]
        self.mass: torch.Tensor | None = None  # router mass [moe layers, experts], summed over the rows seen
        self.moe_layers = [l for l in range(cfg.n_layers) if cfg.is_moe(l)]

    def record(self) -> torch.Tensor:
        self.mass = torch.zeros(len(self.moe_layers), self.cfg.moe_n_experts, device=self.device)
        return self.mass

    def _route(self, x, w, l):
        """The router's projection of the rows [N, D], and the experts and their weights [N, k] it chooses for them."""
        cfg = self.cfg
        i = l - self.moe_layers[0]
        raw = F.linear(x, w["ffn_in"])
        logits = raw[:, cfg.routed_dim:].float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + cfg.norm_eps)
        rank = logits - w["router_bias"].float()
        if self.keep is not None:
            rank = rank.masked_fill(~self.keep[i], -torch.inf)
        ids = rank.topk(cfg.moe_router_topk, dim=-1).indices
        score = logits.gather(1, ids).softmax(-1)
        if self.mass is not None:
            self.mass[i].index_add_(0, ids.flatten(), score.flatten())
        return raw, ids, score

    def _moe(self, x, w, l):
        raw, ids, score = self._route(x, w, l)
        y = self.experts(w, raw[:, :self.cfg.routed_dim].contiguous(), ids)
        return F.linear((score[..., None] * y.float()).sum(1).to(x.dtype), w["latent_up"])

    def _run(self, h, gdn, attn):
        """The layer stack over [N, D] rows; ``gdn`` and ``attn`` are the mixers (whole prompt or one row per stream)."""
        ref, cfg = self.ref, self.cfg
        x = ref._rms(h, cfg.norm_eps)
        bank = x.new_empty(0, *x.shape)
        for l, w in enumerate(self.layers):
            u = ref._rms(ref.attnres_mix(bank, x, self.queries[2 * l], cfg.norm_eps), cfg.norm_eps, w["attn_norm"])
            a = gdn(u, w, l) if cfg.is_gdn(l) else attn(u, w, l)
            if cfg.starts_block(l):
                bank = torch.cat((bank, x[None]))
                h = a
            else:
                h = x + a
            u = ref._rms(ref.attnres_mix(bank, h, self.queries[2 * l + 1], cfg.norm_eps), cfg.norm_eps, w["ffn_norm"])
            x = h + (self._moe(u, w, l) if cfg.is_moe(l) else ref.dense_ffn(u, w["ffn_in"], w["ffn_out"]))
        return ref._rms(ref.attnres_mix(bank, x, self.queries[2 * cfg.n_layers], cfg.norm_eps), cfg.norm_eps, self.out_norm)

    def gdn_layer(self, x, w, state, tail):
        """The rows of a document through a GDN layer, as ``reference.gdn_layer``."""
        return self.ref.gdn_layer(x, w, self.cfg, state, tail)

    def _embed(self, tokens):
        w = self.w
        h = w["emb.audio0"][tokens[:, 0]] + w["emb.audio1"][tokens[:, 1]] + w["emb.text"][tokens[:, self.cfg.n_codebooks]]
        return h.to(self.dtype)

    def audio_logits(self, hidden):
        cap = self.cfg.loss_softcap
        logits = F.linear(hidden, self.w["head.audio"]).float().unflatten(-1, (self.cfg.n_codebooks, -1))
        return cap * torch.tanh(logits / cap)

    def _qkv(self, x, w, positions):
        cfg, n = self.cfg, len(x)
        heads, kv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        q, k, v, gate = F.linear(x, w["attn_in"]).split([heads * hd, kv * hd, kv * hd, heads], -1)
        q = F.rms_norm(q.view(n, heads, hd), (hd,), eps=1e-6) * w["temp_abs"].to(x.dtype)[None, :, None]
        k = F.rms_norm(k.view(n, kv, hd), (hd,), eps=1e-6)
        cs = self.rope[positions].unsqueeze(1)
        q, k = (self.ref.apply_rope(t, cs[..., 0], cs[..., 1]) for t in (q, k))
        # Query heads of one key head are read as one group, so keys and values are never copied per head.
        return q.view(n, kv, heads // kv, hd), k, v.view(n, kv, hd), gate.sigmoid()

    @torch.inference_mode()
    def prefill(self, tokens, ctx_rows=(), past: Cache | None = None):
        """One document's rows [N, 11] after ``past``. ``ctx_rows``: (first row, reference rows). -> hidden [N, D], cache."""
        tokens = tokens.to(self.device)
        n, start = len(tokens), 0 if past is None else int(past.length[0])
        h = self._embed(tokens)
        for row, rows in ctx_rows:
            h[row: row + len(rows)] = rows.to(h.dtype)
        positions = torch.arange(start, start + n, device=self.device)
        mask = torch.arange(start + n, device=self.device)[None] <= positions[:, None]
        gdn_cache, kv_cache = {}, {}

        def gdn(x, w, l):
            state, tail = (None, None) if past is None else (past.gdn[l][0][0].transpose(1, 2), past.gdn[l][1][0])
            y, state, tail = self.gdn_layer(x, w, state, tail)
            gdn_cache[l] = (state.transpose(1, 2)[None].contiguous(), tail[None])
            return y

        def attn(x, w, l):
            q, k, v, gate = self._qkv(x, w, positions)
            k, v = (t.transpose(0, 1)[None] for t in (k, v))
            if past is not None:
                k, v = (torch.cat((old[:, :, :start], new), 2) for old, new in zip(past.kv[l], (k, v)))
            kv_cache[l] = (k, v)
            heads, groups = q.shape[1], q.shape[2]
            y = F.scaled_dot_product_attention(
                q.permute(1, 2, 0, 3).reshape(1, heads * groups, n, -1),
                k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1), attn_mask=mask)[0].transpose(0, 1)
            return F.linear((y * gate[..., None]).flatten(1), w["wo"])

        hidden = self._run(h, gdn, attn)
        return hidden, Cache(gdn_cache, kv_cache, torch.tensor([start + n], device=self.device))

    @torch.inference_mode()
    def step(self, tokens, cache: Cache):
        """The next row of every stream, [B, 11] -> hidden [B, D]. The cache is updated in place, except its length."""
        cfg, hd = self.cfg, self.cfg.gdn_head_dim
        b = len(tokens)
        rows = torch.arange(b, device=self.device)
        size = next(iter(cache.kv.values()))[0].shape[2]
        mask = (torch.arange(size, device=self.device)[None] <= cache.length[:, None])[:, None, None]

        def gdn(x, w, l):
            state, tail = cache.gdn[l]
            mixed = F.linear(x, w["gdn_in"])
            c, z, ab = mixed.split([cfg.gdn_conv_dim, cfg.gdn_value_dim, 2 * cfg.gdn_v_heads], -1)
            ab = ab.float()
            window = torch.cat((tail, c[:, None]), 1)
            conv = F.silu((window * w["conv"].t().to(window.dtype)[None]).sum(1)).float()
            q, k, v = conv.split([cfg.gdn_inner_dim, cfg.gdn_inner_dim, cfg.gdn_value_dim], -1)
            group = cfg.gdn_v_heads // cfg.gdn_qk_heads

            def unit(t):
                t = t.view(b, -1, hd)
                return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(group, 1)

            q, k, v = unit(q), unit(k), v.view(b, -1, hd)
            g = -w["A_log"].float().exp() * F.softplus(ab[:, :cfg.gdn_v_heads] + w["dt_bias"].float())
            state.mul_(g.exp()[..., None, None])
            new = (v - torch.einsum("bhkv,bhk->bhv", state, k)) * ab[:, cfg.gdn_v_heads:].sigmoid()[..., None]
            state.add_(k[..., None] * new[..., None, :])
            o = torch.einsum("bhkv,bhk->bhv", state, q) * hd ** -0.5
            o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-5) * w["out_weight"].float()
            tail.copy_(window[:, 1:])
            return F.linear((o * F.silu(z.float().view(b, -1, hd))).flatten(1).to(x.dtype), w["wo"])

        def attn(x, w, l):
            q, k, v, gate = self._qkv(x, w, cache.length)
            keys, values = cache.kv[l]
            keys[rows, :, cache.length] = k
            values[rows, :, cache.length] = v
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask).flatten(1, 2)
            return F.linear((y * gate[..., None]).flatten(1), w["wo"])

        return self._run(self._embed(tokens.to(self.device)), gdn, attn)


def sample_rows(x, sampling, u, force, allow_eoa, recent):
    """``zonos3.sampling.sample_audio_row`` for many streams: x [B, 10, V], u / force / allow_eoa [B, 10], recent [B, 96, 6]."""
    from zonos3.sampling import MAX_CANDIDATES, PENALTY_CODEBOOKS

    eoa = 4096
    b, c, v = x.shape
    x = x.clone()
    x[..., eoa + 1:] = -torch.inf
    x[..., eoa].masked_fill_(~allow_eoa, -torch.inf)
    window = recent.long().transpose(1, 2)
    seen = torch.zeros(b, c, v, dtype=torch.long, device=x.device)
    seen[:, :PENALTY_CODEBOOKS].scatter_add_(2, window.clamp(0, eoa - 1), ((window >= 0) & (window < eoa)).long())
    penalty = float(sampling.repetition_penalty)
    x = torch.where(seen > 0, torch.where(x > 0, x / penalty, x * penalty), x)
    values, indices = torch.sort(x / max(float(sampling.temperature), 1e-8), dim=-1, descending=True, stable=True)
    values, indices = values[..., :MAX_CANDIDATES], indices[..., :MAX_CANDIDATES]
    k = MAX_CANDIDATES if sampling.top_k <= 0 else min(int(sampling.top_k), MAX_CANDIDATES)
    pos = torch.arange(MAX_CANDIDATES, device=x.device)
    probs = values.masked_fill(pos >= k, -torch.inf).softmax(-1)
    probs = probs.masked_fill(probs.cumsum(-1) - probs > float(sampling.top_p), 0.0)
    hit = (probs.cumsum(-1) > (u * probs.sum(-1))[..., None]) & (probs > 0)
    first = torch.where(hit, pos, MAX_CANDIDATES).amin(-1)
    last = torch.where(probs > 0, pos, -1).amax(-1)
    out = indices.gather(-1, torch.where(first < MAX_CANDIDATES, first, last)[..., None])[..., 0]
    return torch.where(force >= 0, force, out)


class Voice(NamedTuple):
    latents: torch.Tensor
    text: str


NO_REFERENCE = Voice(torch.zeros(0), "")


class Take(NamedTuple):
    """One take to make. ``twin``: keys of the request to change in the version to steer away from (text, voice, pauses, instructions)."""

    text: str
    voice: Voice
    seed: int
    scale: float = 1.0
    twin: dict[str, Any] | None = None
    pauses: bool = False
    history: tuple = ()
    instructions: str | None = None
    cb_cfg: tuple[float, ...] | None = None
    cb_temp: tuple[float, ...] | None = None


class SmallEngine:
    def __init__(self, backbone: Backbone, tokenizer, refcomp_weights, wave_encoder=None, decoder=None):
        self.lm, self.tok, self.refcomp = backbone, tokenizer, refcomp_weights
        self.wave_encoder, self.decoder = wave_encoder, decoder
        self._prefixes: dict[tuple, tuple[Cache, list]] = {}  # with its ops, so the ids in the key stay theirs
        self._learned: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # id of its latents -> latents, rows
        self.refcomp_proj_scale: float = 1.0

    @classmethod
    def load(cls, artifact: str | Path, experts: Callable | None = None, device="cuda", stream=False) -> SmallEngine:
        from safetensors import safe_open
        from zonos3.codec.codec import Decoder
        from zonos3.config import ModelConfig
        from zonos3.tokenizer import SuperBPE
        from zonos3.wave_encoder import load_wave_encoder

        artifact = Path(artifact)

        def read(name, device=device):
            with safe_open(str(artifact / name), framework="pt", device=str(device)) as f:
                return {k: f.get_tensor(k) for k in f.keys()}

        cfg = ModelConfig.from_params(json.loads((artifact / "config.json").read_text())["model"])
        experts_file = "lm_experts_nvfp4.safetensors"
        weights = ChainMap(read("lm_dense.safetensors"), OnDisk(artifact / experts_file) if stream else read(experts_file))
        return cls(
            Backbone(cfg, weights, experts if experts is not None else __import__("yarimasune.kernels", fromlist=["default_experts"]).default_experts(device), device, stream=stream),
            SuperBPE.load(artifact / "tokenizer.json"),
            read("refcomp.safetensors"),
            load_wave_encoder(artifact / cfg.wave_encoder, device),
            Decoder.load(artifact, device),
        )

    def voice(self, clips: Iterable[tuple[torch.Tensor, int]], texts: Iterable[str]) -> Voice:
        """One speaker from several clips: joined with 0.25 s of silence, as in every earlier experiment."""
        from zonos3.audio import resample

        device = self.lm.device
        parts = []
        for wave, rate in clips:
            parts += [resample(wave.to(device), rate, 44100), torch.zeros(11025, device=device)]
        with torch.inference_mode():
            return Voice(self.wave_encoder.encode(torch.cat(parts[:-1])), " ".join(texts))

    def learned_voice(self, rows: torch.Tensor) -> Voice:
        """The voice of a voice file: ``rows`` [N, D] stand where a reference would put its embedded rows."""
        voice = Voice(torch.zeros(2, 10, dtype=torch.long), "")
        self._learned[id(voice.latents)] = voice.latents, rows
        return voice

    def prompt(self, take: Take, twin: bool = False):
        from zonos3 import prompt

        change = take.twin if twin else {}
        voice = change.get("voice", take.voice)
        instructions = change.get("instructions", take.instructions)
        return prompt.tts(
            self.tok, change.get("text", take.text),
            [] if voice is NO_REFERENCE else [prompt.Reference(voice.latents, voice.text)],
            instructions=instructions,
            pauses=change.get("pauses", take.pauses), history=take.history)

    def _prefill_ops(self, ops, past=None):
        from zonos3 import prompt, refcomp

        rows = prompt.build_rows(ops)
        dtype = torch.bfloat16 if self.lm.dtype == torch.float16 else self.lm.dtype  # fp16 may overflow in this encoder
        rc = self.refcomp
        if rc is not None and self.refcomp_proj_scale != 1.0:
            s = self.refcomp_proj_scale
            rc = {k: (v * s if k in ("proj.weight", "proj.bias") else v) for k, v in rc.items()}
        refs = [
            (s.row, refcomp.refcomp_rows(rc, [(s.codes, s.x)], self.lm.cfg, self.lm.device, dtype))
            for s in rows.ctx
        ]
        return self.lm.prefill(rows.tokens, refs, past)

    def _prefill_learned(self, ops, rows: torch.Tensor) -> tuple[torch.Tensor, Cache]:
        """A voice file was learned without the mark of the pause mode, so the mark goes where a prompt has it."""
        from zonos3 import prompt
        from zonos3.config import TOKENS

        rows = rows.to(self.lm.device, self.lm.dtype)
        for i, op in enumerate(ops):
            if getattr(op, "ids", None) == (TOKENS["pauses"],):
                at, mark = prompt.count_rows(ops[:i]), prompt.build_rows([op]).tokens.to(self.lm.device)
                rows = torch.cat((rows[:at], self.lm._embed(mark), rows[at:]))
        return self.lm.prefill(torch.zeros(len(rows), self.lm.cfg.n_codebooks + 1, dtype=torch.long), [(0, rows)])

    def prefix(self, p) -> Cache | None:
        """Cache of the part of a prompt that holds the voice, computed once per voice and pause mode."""
        ops = p.ops[:p.cut]
        if not ops:
            return None
        key = tuple(id(op.codes) if hasattr(op, "codes") else tuple(map(int, op.ids)) for op in ops)
        if key not in self._prefixes:
            learned = next((self._learned[k][1] for k in key if k in self._learned), None)
            _, cache = self._prefill_ops(ops) if learned is None else self._prefill_learned(ops, learned)
            self._prefixes[key] = cache, p.ops
        return self._prefixes[key][0]

    def prefill(self, p, more=()) -> tuple[torch.Tensor, Cache]:
        """Hidden rows after the voice and the cache of a prompt, optionally followed by ``more`` ops."""
        return self._prefill_ops([*p.ops[p.cut:], *more], self.prefix(p))

    def release(self) -> None:
        """Give up the model's memory, on the GPUs and off them, for what the same process does next."""
        for layer in self.lm.layers:
            layer.clear()
        self._prefixes.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch._C._host_emptyCache()

    def set_keep(self, keep: torch.Tensor | None) -> None:
        self.lm.keep = keep
        self._prefixes.clear()

    @torch.inference_mode()
    def generate(self, takes: list[Take], sampling=None) -> list[dict[str, Any]]:
        """Codes [frames, 10] and stop reason of every take, all in one batch."""
        from zonos3.program import Finished, Frames
        from zonos3.sampling import AUDIO_DEFAULT, Uniforms

        sampling = sampling or AUDIO_DEFAULT
        device = self.lm.device
        done: dict[tuple, tuple] = {}
        hiddens, caches, programs, streams = [], [], [], []  # streams: (take, its weight in that take's logits)
        for i, take in enumerate(takes):
            sides = [(False, take.scale)] + ([(True, 1.0 - take.scale)] if take.twin else [])
            for twin, weight in sides:
                change = take.twin if twin else {}
                voice = change.get("voice", take.voice)
                key = (
                    change.get("text", take.text),
                    id(voice.latents),
                    change.get("pauses", take.pauses),
                    id(take.history),
                    change.get("instructions", take.instructions),
                )
                p = self.prompt(take, twin)
                if key not in done:
                    hidden, cache = self.prefill(p)
                    done[key] = hidden[-1:], cache
                hiddens.append(done[key][0])
                caches.append(done[key][1])
                streams.append((i, weight))
                if not twin:
                    programs.append(p.program)
        cache = stack(caches, max(p.max_rows for p in programs) + 1)
        hidden = torch.cat(hiddens)
        draws = [Uniforms(t.seed) for t in takes]
        frames: list[list] = [[] for _ in takes]
        reason = [""] * len(takes)
        recent = torch.full((len(takes), 96, 6), -1, dtype=torch.int32, device=device)
        active = list(range(len(takes)))
        while True:
            owner = torch.tensor([active.index(i) for i, _ in streams], device=device)
            weight = torch.tensor([w for _, w in streams], device=device)
            # full + (scale - 1) * (full - twin), written as one weighted sum per take
            logits = self.lm.audio_logits(hidden) * weight[:, None, None]
            mixed = logits.new_zeros(len(active), *logits.shape[1:]).index_add_(0, owner, logits)
            controls = [programs[i].audio_controls() for i in active]
            u = torch.tensor([draws[i].next()[:10] for i in active], device=device)
            force, allow = (torch.stack([c[j] for c in controls]).to(device) for j in (0, 1))
            codes = sample_rows(mixed, sampling, u, force, allow, recent)
            recent = torch.cat((recent[:, 1:], codes[:, None, :6].where(codes[:, None, :6] < 4096, -1).int()), 1)
            host = codes.cpu()
            row_of, still = {}, []
            for n, i in enumerate(active):
                for event in programs[i].on_audio(host[n]):
                    if isinstance(event, Frames):
                        frames[i].append(event.codes)
                    elif isinstance(event, Finished):
                        reason[i] = event.reason
                if programs[i].pending:
                    row_of[i] = programs[i].pending.popleft()
                    still.append(n)
            if not still:
                break
            if len(still) < len(active):
                left = {active[n] for n in still}
                rows = torch.tensor([s for s, (i, _) in enumerate(streams) if i in left], device=device)
                cache, recent = cache.pick(rows), recent[torch.tensor(still, device=device)]
                streams = [s for s in streams if s[0] in left]
                active = [active[n] for n in still]
            hidden = self.lm.step(torch.stack([row_of[i] for i, _ in streams]), cache)
            cache = cache._replace(length=cache.length + 1)
        empty = torch.zeros(0, 10, dtype=torch.int16)
        return [{"codes": torch.cat(f) if f else empty, "stop": r} for f, r in zip(frames, reason)]

    def generate_all(self, takes: list[Take], at_once: int = 80) -> list[dict[str, Any]]:
        """``generate`` in batches that fit: ``at_once`` takes, or fewer when the GPU's memory runs out."""
        out: list[dict[str, Any]] = []
        while len(out) < len(takes):
            try:
                out += self.generate(takes[len(out): len(out) + at_once])
                print("takes", len(out), "/", len(takes), flush=True)
                continue
            except torch.OutOfMemoryError:
                if at_once == 1:
                    raise
            at_once //= 2
            torch.cuda.empty_cache()
        return out

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        self.decoder.model.eager_shapes.clear()  # a length seen twice would be captured as a CUDA graph, for one replay
        return self.decoder.decode(codes.long().t()[None])[0].float().cpu()


DECODE_FRAMES = 512  # frames of a run of the decoder's trunk, with the padding: about 8 takes; 16 are slower than 4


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
