"""YARIMASUNE: ZONOS3-Small on a 22 GB L4 (or an A100), for many takes at once.

Memory
1. A layer keeps its own number of experts, and only their rows are read from the file.
2. ``head.text``, which speech does not use, is never loaded. ``wave_encoder`` and ``refcomp`` are loaded when a
   reference recording is encoded and freed after it. The codec decoder stays, unless ``decode_many`` is told otherwise.

Speed (``yarimasune_kernels.py``)
3. One Triton launch per GDN layer, a preallocated ``AttnResBank``, sampling on the GPU, CUDA graphs.
4. An expert is read once for all the rows that chose it (``grouped_experts``).
5. ``generate_fast`` keeps a fixed number of rows: a take that ends leaves its rows to the next one.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from torch.nn import functional as F

from . import base as se

SLOTS = 32  # rows of a batch: takes, or a take and its twin
SMALL_BATCH = 8  # up to here a CUDA graph over rows that have ended is faster than a smaller batch without one
IDLE = [0.5] * 10, torch.full((10,), -1), torch.zeros(10, dtype=torch.bool)  # draws and controls of a row nobody reads


def compute_nonuniform_keep(
    calib_mass: np.ndarray,
    avg_k: int,
    min_k: int = 16,
    max_k: int | None = None,
) -> list[np.ndarray]:
    """Allocate per-layer expert counts with mean ``avg_k`` by maximizing total normalized router mass.

    Returns a list of sorted int64 index arrays, one per MoE layer.
    """
    n_layers, n_experts = calib_mass.shape
    if max_k is None:
        max_k = n_experts
    if not (min_k <= avg_k <= max_k <= n_experts):
        raise ValueError(f"invalid bounds: min_k={min_k}, avg_k={avg_k}, max_k={max_k}, n_experts={n_experts}")

    c_norm = calib_mass.astype(np.float64)
    c_norm = c_norm / np.maximum(c_norm.sum(axis=1, keepdims=True), 1e-12)
    order = np.argsort(-c_norm, axis=1)

    keep = np.zeros((n_layers, n_experts), dtype=bool)
    for l in range(n_layers):
        keep[l, order[l, :min_k]] = True

    total_budget = int(round(avg_k * n_layers))
    remaining = total_budget - n_layers * min_k
    if remaining > 0:
        eligible = ~keep
        if max_k < n_experts:
            for l in range(n_layers):
                eligible[l, order[l, max_k:]] = False
        scores = np.where(eligible, c_norm, -1.0).ravel()
        top_idx = np.argpartition(-scores, remaining - 1)[:remaining]
        keep.ravel()[top_idx] = True

    return [np.flatnonzero(keep[l]).astype(np.int64) for l in range(n_layers)]


def slice_moe_layer_tensors(
    layer_w: dict[str, torch.Tensor],
    routed_dim: int,
    keep_idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Physically slice one MoE layer's router & expert tensors on dim 0 to ``keep_idx``."""
    out = dict(layer_w)
    idx = keep_idx.to(dtype=torch.long)

    ffn_in = layer_w["ffn_in"]
    out["ffn_in"] = torch.cat(
        (ffn_in[:routed_dim], ffn_in[routed_dim:].index_select(0, idx)), dim=0
    ).contiguous()
    out["router_bias"] = layer_w["router_bias"].index_select(0, idx).contiguous()

    expert_keys = (
        "w13", "w2",
        "w13.packed", "w13.block_scale", "w13.global_scale",
        "w2.packed", "w2.block_scale", "w2.global_scale",
        "w13.q", "w13.s", "w2.q", "w2.s",
    )
    for k in expert_keys:
        if k in layer_w:
            out[k] = layer_w[k].index_select(0, idx).contiguous()
    return out


def read_experts(file, name: str, keep: np.ndarray) -> torch.Tensor:
    """Rows ``keep`` (sorted) of a tensor in an open safetensors file; rows that follow each other are read at once."""
    rows = file.get_slice(name)
    runs = np.split(keep, np.flatnonzero(np.diff(keep) != 1) + 1)
    return torch.cat([rows[int(run[0]): int(run[-1]) + 1] for run in runs])


def read_layer(get: Callable, names, cfg, l: int, keep: np.ndarray | None, dtype: torch.dtype,
               device="cpu") -> dict[str, torch.Tensor]:
    """A layer with the experts ``keep`` only, by default all. ``get(name, keep)`` reads a tensor, best to ``device``."""
    from zonos3 import reference

    w = reference._layer_weights(lambda name: get(name, keep), names, cfg, l, device, dtype)
    if keep is not None:
        w |= slice_moe_layer_tensors({k: w[k] for k in ("ffn_in", "router_bias")}, cfg.routed_dim, torch.from_numpy(keep).to(device))
    return w


def blank_cache(like: se.Cache, rows: int, room: int) -> se.Cache:
    """A cache of ``rows`` streams with ``room`` positions each, shaped as the single stream ``like``."""
    def blank(t, *shape):
        return torch.zeros(rows, *shape, dtype=t.dtype, device=like.length.device)

    gdn = {l: tuple(blank(t, *t.shape[1:]) for t in pair) for l, pair in like.gdn.items()}
    kv = {l: tuple(blank(t, t.shape[1], room, t.shape[3]) for t in pair) for l, pair in like.kv.items()}
    return se.Cache(gdn, kv, blank(like.length))


def seat(cache: se.Cache, row: int, one: se.Cache) -> None:
    """Overwrite a row with the single stream ``one``, in place: a CUDA graph keeps the addresses it was captured with.
    What an earlier stream left behind the new length is masked until the new one has written over it. Does not wait
    for the GPU, so ``one`` must not change afterwards."""
    for layers, new in ((cache.gdn, one.gdn), (cache.kv, one.kv)):
        for l, pair in new.items():
            for old, t in zip(layers[l], pair):
                old[(row, slice(None), slice(t.shape[2])) if layers is cache.kv else row].copy_(t[0], non_blocking=True)
    cache.length[row] = one.length[0]


def to_host(cache: se.Cache) -> se.Cache:
    """The states of a waiting take, out of the GPU's memory, where the GPU can fetch them without the host."""
    def move(t):
        return torch.empty(t.shape, dtype=t.dtype, pin_memory=t.is_cuda).copy_(t)

    return cache._replace(**{k: {l: tuple(map(move, pair)) for l, pair in getattr(cache, k).items()} for k in ("gdn", "kv")})


def shrink(cache: se.Cache, rows: torch.Tensor) -> se.Cache:
    """``cache.pick(rows)`` in place, a layer at a time: the whole cache never exists twice."""
    for layers in (cache.gdn, cache.kv):
        for l in layers:
            layers[l] = tuple(t[rows] for t in layers[l])
    return cache._replace(length=cache.length[rows])


class YarimasuneBackbone(se.Backbone):
    """Backbone loaded lazily on CPU with per-layer expert slicing and no ``head.text``."""

    def __init__(
        self,
        cfg,
        artifact: Path,
        experts: Callable,
        precision: str = "nvfp4",
        keep_indices: list[np.ndarray] | None = None,
        hybrid_resident_indices: list[np.ndarray] | None = None,
        peer_indices: list[np.ndarray] | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        from safetensors import safe_open
        from zonos3 import reference

        self.ref, self.cfg, self.experts, self.device, self.dtype = reference, cfg, experts, device, dtype
        self.keep = None
        self.mass = None
        self.moe_layers = [l for l in range(cfg.n_layers) if cfg.is_moe(l)]
        self.n_blocks = sum(1 for l in range(cfg.n_layers) if cfg.starts_block(l))
        self.keep_indices = keep_indices
        self.hybrid_pool = None

        if keep_indices is not None and hybrid_resident_indices is not None:
            raise ValueError("specify either keep_indices (pruned) or hybrid_resident_indices (lossless 256), not both")
        if keep_indices is not None and len(keep_indices) != len(self.moe_layers):
            raise ValueError(f"keep_indices has {len(keep_indices)} layers, expected {len(self.moe_layers)}")
        if hybrid_resident_indices is not None and len(hybrid_resident_indices) != len(self.moe_layers):
            raise ValueError(f"hybrid_resident_indices has {len(hybrid_resident_indices)} layers, expected {len(self.moe_layers)}")

        dense_path = artifact / "lm_dense.safetensors"
        experts_path = artifact / f"lm_experts_{precision}.safetensors"

        with safe_open(str(dense_path), framework="pt", device="cpu") as f_dense, \
             safe_open(str(experts_path), framework="pt", device="cpu") as f_exp:
            dense_keys = set(f_dense.keys())
            exp_keys = set(f_exp.keys())

            def get_cpu(name: str, keep: np.ndarray | None = None) -> torch.Tensor:
                if name in dense_keys:
                    return f_dense.get_tensor(name)
                return f_exp.get_tensor(name) if keep is None else read_experts(f_exp, name, keep)

            proxy = {k: True for k in dense_keys | exp_keys}

            self.w = {
                k: f_dense.get_tensor(k).to(device=device, dtype=dtype)
                for k in ("emb.audio0", "emb.audio1", "emb.text", "head.audio")
            }
            self.queries = f_dense.get_tensor("queries").to(device=device, dtype=dtype)
            self.out_norm = f_dense.get_tensor("out_norm").to(device=device, dtype=dtype)
            self.rope = reference.rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta, device=device)

            expert_suffixes = (
                "w13", "w2", "w13.packed", "w13.block_scale", "w13.global_scale",
                "w2.packed", "w2.block_scale", "w2.global_scale", "w13.q", "w13.s", "w2.q", "w2.s",
            )
            self.layers = []
            for l in range(cfg.n_layers):
                if cfg.is_moe(l) and hybrid_resident_indices is not None:
                    # Keep dense/router tensors on GPU; expert tensors will be managed by HybridExpertPool
                    w_cpu = reference._layer_weights(get_cpu, proxy, cfg, l, "cpu", dtype)
                    w_dense = {k: v.to(device) for k, v in w_cpu.items() if k not in expert_suffixes}
                    self.layers.append(w_dense)
                else:
                    keep = keep_indices[l - self.moe_layers[0]] if cfg.is_moe(l) and keep_indices is not None else None
                    self.layers.append({k: v.to(device) for k, v in read_layer(get_cpu, proxy, cfg, l, keep, dtype).items()})

            if hybrid_resident_indices is not None:
                import yarimasune_streaming as ys

                def _iter_cpu_experts():
                    for l in self.moe_layers:
                        w_cpu = reference._layer_weights(get_cpu, proxy, cfg, l, "cpu", dtype)
                        yield {k: v for k, v in w_cpu.items() if k in expert_suffixes}

                self.hybrid_pool = ys.HybridExpertPool(
                    _iter_cpu_experts(), hybrid_resident_indices, experts, device=device, peer_indices=peer_indices
                )
                self.experts = ys.backbone_experts(self.hybrid_pool, [self.layers[l] for l in self.moe_layers])

        gc.collect()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def attend(self, u, w, kv, length, rows, mask) -> torch.Tensor:
        """One row of every stream through an attention layer; its key and value join ``kv`` in place."""
        q, k, v, gate = self._qkv(u, w, length)
        keys, values = kv
        keys[rows, :, length] = k
        values[rows, :, length] = v
        y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask).flatten(1, 2)
        return F.linear((y * gate[..., None]).flatten(1), w["wo"])

    @torch.inference_mode()
    def step_fast(
        self,
        tokens: torch.Tensor,
        cache: se.Cache,
        bank,
        rows: torch.Tensor,
        pos_arange: torch.Tensor,
    ) -> torch.Tensor:
        """Step 2 fused decode step (CUDA-Graph safe: no host syncs, fixed addresses)."""
        from . import kernels as yk

        ref, cfg = self.ref, self.cfg
        mask = (pos_arange[None] <= cache.length[:, None])[:, None, None]
        x = ref._rms(self._embed(tokens), cfg.norm_eps)
        bank.reset()
        for l, w in enumerate(self.layers):
            u = ref._rms(bank.mix(x, self.queries[2 * l]), cfg.norm_eps, w["attn_norm"])
            if cfg.is_gdn(l):
                state, tail = cache.gdn[l]
                a = yk.gdn_step(u, w, state, tail)
            else:
                a = self.attend(u, w, cache.kv[l], cache.length, rows, mask)
            if cfg.starts_block(l):
                bank.push(x)
                h = a
            else:
                h = x + a
            u = ref._rms(bank.mix(h, self.queries[2 * l + 1]), cfg.norm_eps, w["ffn_norm"])
            x = h + (self._moe(u, w, l) if cfg.is_moe(l) else ref.dense_ffn(u, w["ffn_in"], w["ffn_out"]))
        return ref._rms(bank.mix(x, self.queries[2 * cfg.n_layers]), cfg.norm_eps, self.out_norm)


class StepGraph:
    """A step that is called again and again on the same tensors: twice as it is, then captured, then replayed.
    ``capture``: what else ``torch.cuda.graph`` should know."""

    def __init__(self, step: Callable[[], torch.Tensor], **capture):
        self.step, self.capture, self.calls, self.graph, self.out = step, capture, 0, None, None

    def __call__(self) -> torch.Tensor:
        self.calls += 1
        if self.calls < 3:  # the kernels are compiled on the first call
            return self.step()
        if self.graph is None:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, **self.capture):
                self.out = self.step()
            self.graph = graph
        self.graph.replay()
        return self.out


@dataclass
class _Run:
    """A take on its way: its streams (key of the prefilled state, weight in its logits), what it still draws, and the
    rows it has while it runs. The first of them samples."""

    index: int
    program: Any
    draws: Any
    streams: list[tuple[tuple, Any]]
    rows: list[int] = field(default_factory=list)
    frames: list[torch.Tensor] = field(default_factory=list)
    stop: str = ""
    cb_temp: tuple[float, ...] | None = None

    def hear(self, codes: torch.Tensor) -> torch.Tensor | None:
        """Take in the codes [10] of a step -> the tokens of the next one, or None at the end of the take."""
        from zonos3.program import Finished, Frames

        for event in self.program.on_audio(codes):
            if isinstance(event, Frames):
                self.frames.append(event.codes)
            elif isinstance(event, Finished):
                self.stop = event.reason
        return self.program.pending.popleft() if self.program.pending else None

    def result(self) -> dict[str, Any]:
        return {"codes": torch.cat(self.frames) if self.frames else torch.zeros(0, 10, dtype=torch.int16), "stop": self.stop}


class YarimasuneEngine(se.SmallEngine):
    """VRAM-disciplined ZONOS3-Small engine for 22GB L4 and A100 GPUs."""

    def __init__(
        self,
        artifact: Path,
        backbone: YarimasuneBackbone,
        tokenizer,
        device: str = "cuda",
    ):
        super().__init__(backbone, tokenizer, refcomp_weights=None, wave_encoder=None, decoder=None)
        self.artifact = Path(artifact)
        self.device = device

    @classmethod
    def load(
        cls,
        artifact: str | Path,
        precision: str = "nvfp4",
        keep_indices: list[np.ndarray] | None = None,
        hybrid_resident_indices: list[np.ndarray] | None = None,
        peer_indices: list[np.ndarray] | None = None,
        device: str = "cuda",
        grouped: bool | None = None,
    ) -> "YarimasuneEngine":
        """``grouped``: compute an expert once for all its rows; by default wherever the GPU multiplies bf16 matrices."""
        from zonos3.config import ModelConfig
        from zonos3.tokenizer import SuperBPE
        from . import kernels as yk

        artifact = Path(artifact)
        cfg = ModelConfig.from_params(json.loads((artifact / "config.json").read_text())["model"])
        experts = yk.default_experts(device=device, grouped=grouped)
        backbone = YarimasuneBackbone(
            cfg, artifact, experts, precision=precision,
            keep_indices=keep_indices, hybrid_resident_indices=hybrid_resident_indices,
            peer_indices=peer_indices, device=device,
        )
        tok = SuperBPE.load(artifact / "tokenizer.json")
        return cls(artifact, backbone, tok, device=device)

    def _ensure_refcomp(self) -> None:
        if self.refcomp is None:
            from safetensors import safe_open

            with safe_open(str(self.artifact / "refcomp.safetensors"), framework="pt", device=self.device) as f:
                self.refcomp = {k: f.get_tensor(k) for k in f.keys()}

    def _free(self, part: str) -> None:
        if getattr(self, part) is not None:
            setattr(self, part, None)
            gc.collect()
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()

    def release_refcomp(self) -> None:
        self._free("refcomp")

    def release(self) -> None:
        self._free("decoder")
        self._free("refcomp")
        super().release()

    def _prefill_ops(self, ops, past=None):
        from zonos3.prompt import Ctx

        if any(isinstance(op, Ctx) for op in ops):
            self._ensure_refcomp()
        return super()._prefill_ops(ops, past)

    def voice(self, clips: Iterable[tuple[torch.Tensor, int]], texts: Iterable[str]) -> se.Voice:
        """Encode reference clips on demand and immediately free ``wave_encoder`` from VRAM."""
        from zonos3.audio import resample
        from zonos3.wave_encoder import load_wave_encoder

        enc = load_wave_encoder(self.artifact / self.lm.cfg.wave_encoder, self.device)
        try:
            parts = []
            for wave, rate in clips:
                parts += [resample(wave.to(self.device), rate, 44100), torch.zeros(11025, device=self.device)]
            with torch.inference_mode():
                latents = enc.encode(torch.cat(parts[:-1]))
            return se.Voice(latents, " ".join(texts))
        finally:
            del enc
            gc.collect()
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()

    def warm_prefix(self, voice: se.Voice, pauses: bool = False) -> None:
        """Prefill and cache a voice prefix, then free ``refcomp`` before generation."""
        p = self.prompt(se.Take("テスト。", voice, 0, pauses=pauses))
        _ = self.prefix(p)
        self.release_refcomp()

    def generate_fast(self, takes: list[se.Take], sampling=None, use_cuda_graph: bool | None = None,
                      slots: int = SLOTS) -> list[dict[str, Any]]:
        """``generate`` with the kernels of ``yarimasune_kernels`` in at most ``slots`` rows.

        With more takes than rows, a take that ends leaves its rows to the next in line. Then the batch shrinks with every
        take that ends. ``use_cuda_graph``: by default while takes wait, and to the end in a batch of up to
        ``SMALL_BATCH`` rows; True keeps the graph and the size of the batch to the end; False never captures one.
        When memory runs out, the takes that are not finished start over in half the rows."""
        done: dict[int, dict[str, Any]] = {}
        widest = max((2 if t.twin else 1 for t in takes), default=1)
        while len(done) < len(takes):
            left = [i for i in range(len(takes)) if i not in done]
            rows = max(widest, min(slots, sum(2 if takes[i].twin else 1 for i in left)))
            try:
                self._generate(takes, left, rows, sampling, use_cuda_graph, done)
                continue
            except torch.OutOfMemoryError:
                if rows == widest:
                    raise
            slots = rows // 2  # out of the handler, whose exception holds on to the tensors of the failed batch
            print("out of memory with", rows, "rows, next:", slots, flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return [done[i] for i in range(len(takes))]

    def _can_graph(self) -> bool:
        return str(self.lm.device).startswith("cuda") and self.lm.hybrid_pool is None

    def _prepare(self, takes: list[se.Take], left: list[int], park: bool) -> tuple[list[_Run], dict[tuple, tuple]]:
        """The takes ``left`` to make, and the hidden row and cache after every distinct prompt of theirs."""
        from zonos3.sampling import Uniforms

        runs, states = [], {}
        for i in left:
            take, streams = takes[i], []
            if take.cb_cfg is not None:
                main_w: Any = tuple(float(s) for s in take.cb_cfg)
                twin_w: Any = tuple(1.0 - float(s) for s in take.cb_cfg)
            else:
                main_w, twin_w = take.scale, 1.0 - take.scale
            for twin, weight in [(False, main_w)] + ([(True, twin_w)] if take.twin else []):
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
                if key not in states:
                    hidden, cache = self.prefill(p)
                    states[key] = hidden[-1], to_host(cache) if park else cache
                streams.append((key, weight))
                if not twin:
                    program = p.program
            runs.append(_Run(i, program, Uniforms(take.seed), streams, cb_temp=take.cb_temp))
        self.release_refcomp()
        return runs, states

    @torch.inference_mode()
    def _generate(self, takes, left, rows, sampling, use_cuda_graph, done) -> None:
        """Make the takes ``left`` in ``rows`` rows and put each into ``done`` as it ends."""
        from zonos3.sampling import AUDIO_DEFAULT
        from . import kernels as yk

        lm, device = self.lm, self.lm.device
        runs, states = self._prepare(takes, left, park=sum(2 if takes[i].twin else 1 for i in left) > rows)
        room = max(int(states[key][1].length[0]) + run.program.max_rows + 2 for run in runs for key, _ in run.streams)
        cache = blank_cache(next(iter(states.values()))[1], rows, room)
        hidden = torch.zeros(rows, lm.cfg.dim, device=device, dtype=lm.dtype)
        bank = yk.AttnResBank(lm.n_blocks, rows, lm.cfg.dim, lm.cfg.norm_eps, device=device, dtype=lm.dtype)
        sp = sampling or AUDIO_DEFAULT
        sampler = yk.GpuSamplerState(rows, sp, device=device, codebooks=lm.cfg.n_codebooks)
        base_temp = float(sp.temperature)
        books = lm.cfg.n_codebooks
        positions = torch.arange(room, device=device)
        waiting, running, free = deque(runs), [], list(range(rows))

        def fill() -> None:
            """Give the free rows to the takes in line."""
            while waiting and len(waiting[0].streams) <= len(free):
                run = waiting.popleft()
                run.rows = [free.pop(0) for _ in run.streams]
                for row, (key, _) in zip(run.rows, run.streams):
                    hidden[row] = states[key][0]
                    seat(cache, row, states[key][1])
                sampler.reset(run.rows[0])
                running.append(run)
            needed = {key for run in waiting for key, _ in run.streams}
            for key in states.keys() - needed:
                del states[key]

        def mixing():
            """The row that samples for each row, each row's per-codebook weight, and per-codebook temperature scale."""
            n = len(cache.length)
            owner = list(range(n))
            weight = [[0.0] * books for _ in range(n)]
            temp_scale = [[1.0] * books for _ in range(n)]
            for run in running:
                for row, (_, share) in zip(run.rows, run.streams):
                    owner[row] = run.rows[0]
                    weight[row] = list(share) if isinstance(share, (tuple, list)) else [float(share)] * books
                if run.cb_temp is not None:
                    temp_scale[run.rows[0]] = [base_temp / float(t) for t in run.cb_temp]
            return (
                torch.tensor(owner, device=device),
                torch.tensor(weight, device=device, dtype=torch.float32),
                torch.tensor(temp_scale, device=device, dtype=torch.float32),
            )

        def stepper(cache: se.Cache):
            """The place for the next tokens of every row of ``cache``, and the step that reads them there."""
            order = torch.arange(len(cache.length), device=device)
            tokens = torch.zeros(len(order), 11, dtype=torch.long, device=device)

            def step() -> torch.Tensor:
                out = lm.step_fast(tokens, cache, bank, order, positions)
                cache.length.add_(1).clamp_(max=room - 1)
                return out

            return tokens, step

        fill()
        owner, weight, temp_scale = mixing()
        tokens, step = stepper(cache)
        to_the_end = self._can_graph() and (rows <= SMALL_BATCH if use_cuda_graph is None else use_cuda_graph)
        if to_the_end or (self._can_graph() and use_cuda_graph is None and waiting):
            step = StepGraph(step)
        while running:
            logits = lm.audio_logits(hidden).float() * weight[:, :, None]
            logits = torch.zeros_like(logits).index_add_(0, owner, logits)
            logits = logits * temp_scale[:, :, None]
            inputs = [IDLE] * len(tokens)
            for run in running:
                inputs[run.rows[0]] = run.draws.next()[:10], *run.program.audio_controls()
            u, force, allow = zip(*inputs)
            codes = sampler.sample(
                logits, torch.tensor(u, device=device), torch.stack(force).to(device), torch.stack(allow).to(device)).cpu()

            following = torch.zeros(len(tokens), 11, dtype=torch.long)
            still = []
            for run in running:
                tokens_of_run = run.hear(codes[run.rows[0]])
                if tokens_of_run is not None:
                    following[run.rows] = tokens_of_run
                    still.append(run)
                else:
                    done[run.index] = run.result()
                    free += run.rows
            running[:] = still

            if free and running and not waiting and not to_the_end:
                alive = sorted(row for run in running for row in run.rows)
                kept = torch.tensor(alive, device=device)
                step = None  # with its graph, which holds the old cache
                cache = shrink(cache, kept)
                sampler.pick(kept)
                bank.pick(kept)
                for run in running:
                    run.rows = [alive.index(row) for row in run.rows]
                free, following = [], following[alive]
                owner, weight, temp_scale = mixing()
                tokens, step = stepper(cache)
            if running:
                tokens.copy_(following)
                hidden = step()
            if free and waiting:
                fill()
                owner, weight, temp_scale = mixing()

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if self.decoder is None:
            from zonos3.codec.codec import Decoder

            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()
            self.decoder = Decoder.load(self.artifact, self.device)
        return super().decode(codes)

    def decode_many(self, codes_list: list[torch.Tensor], release_decoder: bool = False) -> list[torch.Tensor]:
        """Waveforms of takes. The decoder stays on the GPU for the next call; ``release_decoder`` gives its 1.93 GiB back,
        for a model or a batch that needs them."""
        try:
            return [self.decode(codes) if len(codes) else torch.zeros(2940) for codes in codes_list]
        finally:
            if release_decoder:
                self._free("decoder")
