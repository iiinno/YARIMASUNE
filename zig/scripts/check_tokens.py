#!/usr/bin/env python3
"""Zig のプロンプトの行を、公式の `zonos3.prompt.tts` と比べる。使い方: check_tokens.py <公式の checkout> <重みの場所> <zig>"""
import subprocess
import sys
from pathlib import Path

from official import use_official_source

official, weights, zig = map(Path, sys.argv[1:4])
use_official_source(official)
from zonos3 import prompt
from zonos3.program import chunk_max_frames
from zonos3.tokenizer import SuperBPE

tok = SuperBPE.load(weights / "tokenizer.json")
CASES = [
    ("こんにちは、今日はいい天気ですね。", None, False),
    ("えっ、ほんとに?!  2026年12月29日、1,234円(税込)だって……", None, False),
    ("ちょっと待って。[pause:0.5]うん、もう大丈夫。", None, True),
    ("Hello, world! It's a test.\nNew line…", "Clean dry vocal booth recording, natural relaxed everyday Japanese conversation.", False),
    ("ｶﾞｷﾞ カ゛ 👩‍👩‍👧 é が 　全角　空白", "Whisper.", False),
    ("あ", None, False),
    ("[laugh] それはないでしょ [sigh]", None, False),
]
bad = 0
for text, instructions, pauses in CASES:
    want = prompt.build_rows(prompt.tts(tok, text, instructions=instructions, pauses=pauses).ops).tokens[:, 10].tolist()
    args = [zig, "tokenize", "--model-dir", weights, "--text", text] + (["--instructions", instructions] if instructions else []) + (["--pauses"] if pauses else [])
    first, last = subprocess.run(args, check=True, capture_output=True, text=True).stderr.strip().split("\n")[-2:]
    got = [int(t) for t in first.split()]
    frames = f"上限 {chunk_max_frames(text)} フレーム" in last
    ok = got == want and frames
    bad += not ok
    print("OK" if ok else "NG", repr(text)[:50], "" if ok else f"\n  公式 {want}\n  Zig  {got}\n  {last}")
sys.exit(bad > 0)
