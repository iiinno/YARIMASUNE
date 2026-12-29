#!/usr/bin/env python3
"""`quantize` が書いた 8 bit の重みを、元の bf16 の値に照らす。

使い方: check_quantize.py <重みの場所>
"""
import sys
from pathlib import Path

import torch
from safetensors import safe_open

base, q8 = (safe_open(str(Path(sys.argv[1]) / f"lm_dense{s}.safetensors"), "pt") for s in ("", "_q8"))
names = set(q8.keys())
worst = 1e9
for name in base.keys():
    w = base.get_tensor(name)
    if name == "head.text":  # 話すときには使わない
        continue
    if name in names:
        assert torch.equal(w, q8.get_tensor(name)), name
        continue
    w, got = w.float(), q8.get_tensor(f"{name}.q8").float() * q8.get_tensor(f"{name}.q8_scale").repeat_interleave(64, 1)
    worst = min(worst, float(10 * torch.log10(w.square().sum() / (w - got).square().sum())))
print(f"最も悪い行列で SNR {worst:.1f} dB {'OK' if worst > 40 else 'NG'}")
sys.exit(worst <= 40)
