"""Measure per-layer MoE router mass on user-supplied open calibration data to build a custom ``router.npz``.

YARIMASUNE does not ship pruned model weights or private calibration tables. Users who want non-uniform expert
pruning (e.g., ``avg_k=96`` for 22-24 GB GPUs or ``avg_k=144`` for dual T4 15 GB GPUs) can run this utility on
any open-license speech corpus matching their target language/domain.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def compute_nonuniform_keep(
    calib_mass: np.ndarray,
    avg_k: int,
    min_k: int = 16,
    max_k: int | None = None,
) -> list[np.ndarray]:
    """Allocate per-layer expert counts with mean ``avg_k`` by maximizing total normalized router mass.

    Pure NumPy (works without PyTorch). Returns a list of 47 sorted expert-index arrays.
    """
    mass = np.asarray(calib_mass, dtype=np.float64)
    n_layers, n_experts = mass.shape
    max_k = n_experts if max_k is None else min(int(max_k), n_experts)
    min_k = max(1, min(int(min_k), max_k))
    budget = int(round(avg_k * n_layers))
    budget = max(min_k * n_layers, min(max_k * n_layers, budget))

    order = np.argsort(-mass, axis=1)
    sorted_mass = np.take_along_axis(mass, order, axis=1)
    row_sums = sorted_mass.sum(axis=1, keepdims=True)
    norm = np.where(row_sums > 0, sorted_mass / np.where(row_sums > 0, row_sums, 1.0), 1.0 / n_experts)

    counts = np.full(n_layers, min_k, dtype=np.int64)
    extra = budget - int(counts.sum())
    if extra > 0:
        gains = []
        for l in range(n_layers):
            for rank in range(min_k, max_k):
                gains.append((float(norm[l, rank]), l))
        gains.sort(key=lambda item: item[0], reverse=True)
        for _, l in gains[:extra]:
            counts[l] += 1

    return [np.sort(order[l, : int(counts[l])]).astype(np.int64) for l in range(n_layers)]


def save_router_mass(path: str | Path, calib_mass: np.ndarray, *, meta: dict | None = None) -> Path:
    """Save a ``[47, 256]`` per-layer router mass table as ``router.npz``."""
    arr = np.asarray(calib_mass, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [layers, experts] router mass array, got shape {arr.shape}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"calib": arr}
    if meta:
        import json

        payload["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez(out, **payload)
    return out


def load_router_mass(path: str | Path) -> np.ndarray:
    """Load ``calib`` array from a ``router.npz`` file."""
    data = np.load(path)
    if "calib" not in data:
        raise KeyError(f"{path} does not contain a 'calib' array (found keys: {list(data.keys())})")
    return np.asarray(data["calib"], dtype=np.float64)


def calibrate_router_mass(
    engine,
    texts: Sequence[str],
    voice=None,
    *,
    seed: int = 0,
    max_steps: int = 120,
    instructions: str | None = None,
) -> np.ndarray:
    """Collect per-layer top-k router probability mass across calibration prompts on a loaded 256-expert engine.

    The returned ``[n_moe_layers, n_experts]`` float64 matrix can be passed directly to
    ``yarimasune.compute_nonuniform_keep(mass, avg_k=...)`` and saved with ``save_router_mass``.
    """
    import torch
    from .base import Take

    lm = engine.lm
    cfg = lm.cfg
    moe_layers = [l for l in range(1, cfg.n_layers)]
    mass = np.zeros((len(moe_layers), cfg.n_experts), dtype=np.float64)

    orig_moe = lm._moe

    def _recording_moe(layer: int, x: torch.Tensor):
        w = lm.layers[layer]
        raw = x @ w["ffn_in"].T
        logits = raw[:, cfg.routed_dim :].float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + cfg.norm_eps
        )
        probs = torch.sigmoid(logits)
        _, ids = torch.topk(probs + w["router_bias"].float(), cfg.top_k, dim=-1)
        weights = probs.gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True)
        idx_np = ids.detach().cpu().numpy().ravel()
        w_np = weights.detach().cpu().numpy().ravel()
        np.add.at(mass[layer - 1], idx_np, w_np)
        return orig_moe(layer, x)

    lm._moe = _recording_moe
    try:
        takes = [
            Take(text=t, voice=voice, seed=seed + i, instructions=instructions)
            for i, t in enumerate(texts)
        ]
        # Limit generation length during calibration when supported by sampling
        from dataclasses import replace
        from zonos3.sampling import AUDIO_DEFAULT

        sampling = replace(AUDIO_DEFAULT, max_frames=max_steps) if hasattr(AUDIO_DEFAULT, "max_frames") else None
        if hasattr(engine, "generate_fast"):
            engine.generate_fast(takes, sampling=sampling)
        else:
            engine.generate(takes, sampling=sampling)
    finally:
        lm._moe = orig_moe

    return mass
