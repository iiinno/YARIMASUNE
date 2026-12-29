#!/usr/bin/env python3
"""Zig の LM のロジットを、公式の計算式(`zonos3.reference`、fp32)と本物の重みで比べる。

使い方: check_lm.py <公式の checkout> <重みの場所> <zig> [--voice 声.safetensors] [--rows 声の行数] [--dense 名前:KL上限 ...]

--dense は Zig に渡す密な重みのファイル。量子化したものも、基準は元の bf16 の重みでの fp32 の計算。
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from official import use_official_source

ap = argparse.ArgumentParser()
ap.add_argument("official", type=Path)
ap.add_argument("weights", type=Path)
ap.add_argument("zig", type=Path)
ap.add_argument("--voice", type=Path)
ap.add_argument("--rows", type=int, default=40)
ap.add_argument("--text", default="えっ、ほんとに?今日はいい天気だね。")
ap.add_argument("--codes", type=Path, help="プロンプトに続ける符号 int16 [10, T] の .npy。渡すと、比べるのは次の音声を決める行だけになる")
ap.add_argument("--frames", type=int, default=45)
ap.add_argument("--keep", type=Path, help="公式の計算の結果を残し、次からはそれを読む")
ap.add_argument("--dense", nargs="+", default=["lm_dense.safetensors:0.005"])
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.set_grad_enabled(False)
use_official_source(args.official)
from zonos3 import prompt, reference as ref
from zonos3.config import ModelConfig
from zonos3.nvfp4 import dequantize_nvfp4
from zonos3.tokenizer import SuperBPE

cfg = ModelConfig.from_params(json.loads((args.weights / "config.json").read_text())["model"])
tokens = prompt.build_rows(prompt.tts(SuperBPE.load(args.weights / "tokenizer.json"), args.text).ops).tokens.long()
n_prompt = len(tokens)
if args.codes:
    codes = torch.from_numpy(np.load(args.codes)[:, : args.frames].copy()).long()
    speech = torch.full((codes.shape[1], tokens.shape[1]), 4097)
    speech[:, 0], speech[1:, 1], speech[:, cfg.n_codebooks] = codes[0], codes[1, :-1], 41088
    tokens = torch.cat((tokens, speech))
dense = safe_open(str(args.weights / "lm_dense.safetensors"), "pt")
experts = safe_open(str(args.weights / "lm_experts_nvfp4.safetensors"), "pt")
get = lambda name: dense.get_tensor(name).float()
eps = cfg.norm_eps


def moe(x, l):
    """`reference.moe_layer` と同じ。使う専門家の重みだけを読む。"""
    raw = F.linear(x, get(f"l{l}.ffn_in"))
    score, ids = ref.route(raw, x, get(f"l{l}.router_bias"), cfg)
    out = torch.zeros(len(x), cfg.routed_dim)
    slices = {n: experts.get_slice(f"l{l}.{n}") for n in ("w13.packed", "w13.block_scale", "w2.packed", "w2.block_scale")}
    scales = {n: experts.get_tensor(f"l{l}.{n}.global_scale") for n in ("w13", "w2")}
    for e in ids.unique().tolist():
        a, b = (dequantize_nvfp4(slices[f"{n}.packed"][e : e + 1], slices[f"{n}.block_scale"][e : e + 1], scales[n][e : e + 1], torch.float32)[0] for n in ("w13", "w2"))
        row, slot = (ids == e).nonzero(as_tuple=True)
        h = raw[row, : cfg.routed_dim] @ a.t()
        out.index_add_(0, row, (h[:, 0::2] * F.silu(h[:, 1::2])) @ b.t() * score[row, slot, None])
    return F.linear(out, get(f"l{l}.latent_up"))


def forward(h):
    x, bank, queries = ref._rms(h, eps), h.new_zeros(0, *h.shape), get("queries")
    rope = ref.rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta)
    for l in range(cfg.n_layers):
        w = {k: get(f"l{l}.{k}") for k in ref._LAYER_KEYS["gdn" if cfg.is_gdn(l) else "attn"]}
        u = ref._rms(ref.attnres_mix(bank, x, queries[2 * l], eps), eps, w["attn_norm"])
        a = ref.gdn_layer(u, w, cfg)[0] if cfg.is_gdn(l) else ref.attention_layer(u, w, cfg, torch.arange(len(h)), rope)
        if cfg.starts_block(l):
            bank, h = torch.cat((bank, x[None])), a
        else:
            h = x + a
        u = ref._rms(ref.attnres_mix(bank, h, queries[2 * l + 1], eps), eps, w["ffn_norm"])
        x = h + (moe(u, l) if cfg.is_moe(l) else ref.dense_ffn(u, get(f"l{l}.ffn_in"), get(f"l{l}.ffn_out")))
    out = ref._rms(ref.attnres_mix(bank, x, queries[2 * cfg.n_layers], eps), eps, get("out_norm"))
    return cfg.loss_softcap * torch.tanh(F.linear(out, get("head.audio")).unflatten(-1, (cfg.n_codebooks, -1)) / cfg.loss_softcap)


h = get("emb.audio0")[tokens[:, 0]] + get("emb.audio1")[tokens[:, 1]] + get("emb.text")[tokens[:, cfg.n_codebooks]]
with tempfile.TemporaryDirectory() as tmp:
    extra = []
    if args.voice:
        rows = safe_open(str(args.voice), "pt").get_tensor("rows")[: args.rows].contiguous()
        save_file({"rows": rows}, f"{tmp}/voice.safetensors")
        h = torch.cat((rows, h[2:]))
        extra = ["--voice", f"{tmp}/voice.safetensors"]
        n_prompt += len(rows) - 2
    if args.codes:
        np.save(f"{tmp}/codes.npy", codes.numpy().astype(np.int16))
        extra += ["--codes", f"{tmp}/codes.npy"]
    first = n_prompt - 1 if args.codes else 0
    start = time.time()
    if args.keep and args.keep.exists():
        want = torch.load(args.keep, weights_only=True)
    else:
        want = forward(h)[..., :4097]
        if args.keep:
            torch.save(want, args.keep)
    print(f"{len(h)} 行のうち {len(h) - first} 行を比べる。PyTorch {time.time() - start:.1f} 秒", flush=True)
    want = want[first:]
    bad = 0
    for item in args.dense:
        name, limit = item.split(":")
        start = time.time()
        subprocess.run([args.zig, "logits", "--model-dir", args.weights, "--dense", name, "--text", args.text, "--threads", str(args.threads), "--out", f"{tmp}/l.f32", *extra], check=True)
        took = time.time() - start
        got = torch.from_numpy(np.fromfile(f"{tmp}/l.f32", np.float32)).view(len(h), cfg.n_codebooks, -1)[first:, :, :4097]
        kl = (want.softmax(-1) * (want.log_softmax(-1) - got.log_softmax(-1))).sum(-1)
        same = (want.argmax(-1) == got.argmax(-1)).float().mean()
        by_row = [round(v, 4) for v in kl.mean(1).tolist()]
        corr = torch.corrcoef(torch.stack((want.flatten(), got.flatten())))[0, 1]
        good = bool(kl.mean() < float(limit))
        bad += not good
        print(f"{name}: KL 平均 {kl.mean():.2e} 最大 {kl.max():.2e} / 最後の行 {kl[-1].mean():.2e}、最大値の一致 {same:.1%}、"
              f"相関 {corr:.6f} (Zig {took:.1f} 秒) {'OK' if good else 'NG'}\n  行ごとの KL: {by_row}", flush=True)
sys.exit(bad > 0)
