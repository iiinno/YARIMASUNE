#!/usr/bin/env python3
"""Zig のデコーダの波形を、公式の PyTorch 実装(fp32)と比べる。

公式は GPU では bf16 で復号する。その丸めによるずれより小さければ合格とし、外れたら終了コード 1。

使い方: check_codec.py <公式の checkout> <重みの場所> <zig の実行ファイル> [--device cpu|gpu] [フレーム数か符号の .npy ...]
"""
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

from official import use_official_source

args = sys.argv[1:]
device = "auto"
if "--device" in args:
    at = args.index("--device")
    device = args[at + 1]
    del args[at : at + 2]
official, weights, zig = map(Path, args[:3])
inputs = args[3:] or ["1", "47", "170"]  # 170 は最初の段の窓 150 を越える
torch.set_num_threads(8)
use_official_source(official)
from zonos3.codec.codec import Decoder

half = Decoder.load(weights, "cpu")
full = Decoder.load(weights, "cpu")
full.model.float()


def snr(got, want):
    return 10 * np.log10((want**2).mean() / ((got - want) ** 2).mean())


ok = True
for name in inputs:
    codes = np.random.default_rng(int(name)).integers(0, 4096, (10, int(name))).astype(np.int16) if name.isdigit() else np.load(name)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(f"{tmp}/c.npy", codes)
        subprocess.run([zig, "decode", "--device", device, "--model-dir", weights, "--codes", f"{tmp}/c.npy", "--out", f"{tmp}/o.wav"], check=True)
        with wave.open(f"{tmp}/o.wav") as f:
            got = np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32767
    want, rounded = (d.decode(torch.from_numpy(codes).long()[None])[0].float().numpy().clip(-1, 1) for d in (full, half))
    assert got.shape == want.shape, (got.shape, want.shape)
    ours, theirs = snr(got, want), snr(rounded, want)
    ok &= bool(ours > theirs)
    print(f"{name} ({codes.shape[1]} フレーム): SNR {ours:.1f} dB、公式の bf16 は {theirs:.1f} dB {'OK' if ours > theirs else 'NG'}", flush=True)
sys.exit(not ok)
