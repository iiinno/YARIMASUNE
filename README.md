# YARIMASUNE

**Fast, lightweight NVFP4 inference engine for [`Zyphra/ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small) on consumer and free cloud GPUs (2× Tesla T4 15 GB, L4 22 GB, RTX 24 GB, A100).**

[日本語版 README はこちら (README.ja.md)](README.ja.md)

> **Engine only:** This repository contains the inference engine and calibration utilities under Apache-2.0. Pruned/modified model weights and speaker datasets are **not** included. Official weights are downloaded directly from `Zyphra/ZONOS3-Small` (Apache-2.0).

---

## Why YARIMASUNE?

The official `Zyphra/ZONOS3-Small` runtime requires an H100 (`sm_90a`, `flash-attn-4`, 40–73 GiB VRAM).
YARIMASUNE runs the 61B MoE (3.9B active) 44.1 kHz speech model in plain PyTorch + self-contained Triton kernels on **Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Hopper (`sm_90`)** GPUs with zero external kernel repos:

- **Self-contained Triton NVFP4 MoE kernels** (`src/yarimasune/kernels.py`):
  - `grouped_experts`: reads each NVFP4 expert once across all batch rows that selected it (`sm_80+` bf16/fp16).
  - `dp4a_grouped_experts` / `block_experts`: PTX `prmt` + exact `int8` `dp4a` fused NVFP4 kernels for `sm_75` (Tesla T4) where `tl.dot` falls back to FMA.
- **Dual-T4 24+24 layer pipeline (`T4Engine`)**:
  - Splits the 48 layers across two 15 GiB T4 GPUs on a clean `AttnResBank` block boundary.
  - Solves FP16 residual overflow (max residual ~95,636 > FP16 max 65,504) via exact `1/64` residual scaling (`DIVIDE = 64`), keeping matrix ops on FP16 Tensor Cores.
  - 2-lane micro-batch pipeline + per-GPU CUDA Graphs + continuous slot recycling.
- **Non-uniform per-layer MoE pruning (`compute_nonuniform_keep`)**:
  - Allocates expert budgets per layer by maximizing normalized router probability mass from a user-calibrated `router.npz` (e.g., average 96 experts/layer for a single 22–24 GB GPU, or 144 experts/layer across 2× T4).
- **Per-codebook CFG & temperature control**:
  - Separate guidance (`cb_cfg`) and temperature (`cb_temp`) across ZAC-1's 10 codebooks, plus `instructions` caching and `refcomp_proj_scale`.

---

## Measured Benchmarks

All numbers below are measured directly on real hardware (not extrapolated).

### Dual Tesla T4 (`2× T4 14.56 GiB`, `sm_75`, non-uniform avg 144 experts/layer)

| Metric | Measured Result | Notes |
|---|---:|---|
| 32 takes (181.9 s speech) | **16.53 s** (**RTF 0.0909**, 11× real-time) | Median of 3 runs, `dp4a` + 2-lane CUDA Graph |
| 64 takes (365.8 s speech) | **30.17 s** (**RTF 0.0825**, 12× real-time) | Continuous slot recycling |
| Held-out ΔCE (`fp16_dp4a − bf16_mv`) | **−0.00323** | No quality loss vs bf16 reference |
| Peak VRAM (32 takes) | **12.81 + 12.50 GiB** | Fits comfortably inside 14.56 GiB × 2 |
| Unfinished takes | **0 / 64** | 100% clean EOS termination |

### Single T4 (`sm_75`) Expert Kernel Speedup (47 MoE layers, `b=12`)

| Kernel | 47-layer Time | Speedup | Effective Bandwidth |
|---|---:|---:|---:|
| Pairwise bf16/fp16 baseline | 386.37 ms | 1.00× | 32.3 GB/s |
| **YARIMASUNE `dp4a_grouped_experts`** | **44.23 ms** | **8.74×** | **120.5 GB/s** |

---

## Installation

```bash
git clone https://github.com/iiinno/YARIMASUNE.git
cd YARIMASUNE
pip install -e ".[gpu]"
```

Requirements: Python 3.10+, PyTorch 2.5+, Triton 3.2+, CUDA GPU (`sm_75` or newer).

---

## Quickstart

### Check detected GPUs

```bash
yarimasune info
```

### Python API (Single GPU: L4 / RTX 24 GB / A100)

```python
from pathlib import Path
from yarimasune import Take, YarimasuneEngine, fetch, use_official_source, write_wav

official_dir, weights_dir = fetch(Path(".yarimasune_cache"), for_inference=True, reference_audio=False)
use_official_source(official_dir)

# Full 256 experts (requires ~40+ GB VRAM), or pass keep_indices from your own router.npz for 22-24 GB GPUs
eng = YarimasuneEngine.load(weights_dir, precision="nvfp4", keep_indices=None, device="cuda")

takes = [Take(text="Hello from YARIMASUNE!", voice=None, seed=42)]
results = eng.generate_fast(takes)
wavs = eng.decode_many([r["codes"] for r in results])
write_wav("out.wav", wavs[0], 44100)
```

### Python API (Dual Tesla T4 `2× 15 GB` with user-calibrated pruning)

```python
from pathlib import Path
from yarimasune import T4Engine, Take, compute_nonuniform_keep, fetch, use_official_source, write_wav
from yarimasune.calibrate import load_router_mass

official_dir, weights_dir = fetch(Path(".yarimasune_cache"), for_inference=True, reference_audio=False)
use_official_source(official_dir)

keep = compute_nonuniform_keep(load_router_mass("router.npz"), avg_k=144)
eng = T4Engine.load(weights_dir, keep_indices=keep)

takes = [Take(text=f"Line {i}", voice=None, seed=100 + i) for i in range(32)]
results = eng.generate_fast(takes)
wavs = eng.decode_many([r["codes"] for r in results])
write_wav("out_00.wav", wavs[0], 44100)
```

### Build Your Own `router.npz` (Optional, for 16–24 GB GPUs)

Because YARIMASUNE does not ship pruned models, you can calibrate expert usage on your own open-license prompts:

```bash
yarimasune calibrate --prompts open_prompts.txt -o router.npz
yarimasune speak "Hello world!" -o out.wav --router router.npz --avg-experts 96
```

---

## Architecture Overview

```
src/yarimasune/
├── setup.py       # Pinned Apache-2.0 Zyphra/ZONOS3-Small fetcher + 16-bit WAV I/O
├── base.py        # Non-Hopper base engine, Take/Voice/Cache types, official source loader
├── kernels.py     # Self-contained Triton kernels (GDN, NVFP4 grouped & dp4a/block, AttnRes, GPU sampler)
├── engine.py      # Single-GPU YarimasuneEngine (L4 / RTX / A100), CUDA Graphs, continuous slot recycling
├── t4.py          # Dual-T4 T4Engine (24+24 layer split, 1/64 FP16 residual, 2-lane pipeline)
├── weights.py     # safetensors to GPU through pinned buffers, only the kept experts (low host RAM)
├── calibrate.py   # Per-layer MoE router mass calibration utility (router.npz)
└── cli.py         # `yarimasune info | speak | calibrate`
```

---

## Testing & Security Audit

```bash
# Run unit & kernel compilation tests
python3 -m unittest discover -s tests -p "test_*.py" -v

# Run security / privacy / leak audit
python3 scripts/security_audit.py
```

---

## License & Attribution

- **YARIMASUNE** is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- Upstream model architecture, prompt builder, tokenizer, and weights belong to **`Zyphra/ZONOS3-Small`** (Apache-2.0).
- See [SECURITY.md](SECURITY.md) for security practices and vulnerability reporting.
