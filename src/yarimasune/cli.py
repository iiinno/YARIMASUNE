"""Command-line interface for YARIMASUNE."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def _parse_floats(spec: str | None) -> tuple[float, ...] | None:
    if not spec:
        return None
    vals = tuple(float(x.strip()) for x in spec.split(",") if x.strip())
    if len(vals) != 10:
        raise argparse.ArgumentTypeError(f"Expected 10 comma-separated floats for codebooks, got {len(vals)}")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yarimasune",
        description="Fast, lightweight NVFP4 inference engine for Zyphra/ZONOS3-Small on consumer GPUs.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    info = sub.add_parser("info", help="Show detected GPUs, CUDA capability, and recommended YARIMASUNE backend.")
    info.set_defaults(func=cmd_info)

    sp = sub.add_parser("speak", help="Synthesize speech from text using Zyphra/ZONOS3-Small via YARIMASUNE.")
    sp.add_argument("text", help="Text to speak.")
    sp.add_argument("-o", "--out", type=Path, required=True, help="Output 16-bit mono WAV path.")
    sp.add_argument("--cache-dir", type=Path, default=Path(".yarimasune_cache"), help="Directory for official repo & weights.")
    sp.add_argument("--backend", choices=("auto", "single", "t4x2"), default="auto", help="Engine backend.")
    sp.add_argument("--router", type=Path, default=None, help="Optional user-calibrated router.npz for non-uniform MoE pruning.")
    sp.add_argument("--avg-experts", type=int, default=None, help="Average experts per layer when --router is provided (e.g. 96 for 24 GB, 144 for T4x2).")
    sp.add_argument("--ref-wav", type=Path, action="append", default=[], help="Reference WAV clip(s) for zero-shot voice cloning.")
    sp.add_argument("--ref-text", action="append", default=[], help="Transcript matching each --ref-wav.")
    sp.add_argument("--instructions", type=str, default=None, help="Optional official ZONOS3-Small instructions.")
    sp.add_argument("--seed", type=int, default=42, help="Random seed.")
    sp.add_argument("--takes", type=int, default=1, help="Number of takes to generate in parallel (seeds seed..seed+takes-1).")
    sp.add_argument("--cb-temp", type=_parse_floats, default=None, help="Optional 10 comma-separated per-codebook temperatures.")
    sp.set_defaults(func=cmd_speak)

    cal = sub.add_parser("calibrate", help="Measure per-layer router mass on your own open prompts to build router.npz.")
    cal.add_argument("--prompts", type=Path, required=True, help="UTF-8 text file with one calibration prompt per line.")
    cal.add_argument("-o", "--out", type=Path, required=True, help="Output router.npz path.")
    cal.add_argument("--cache-dir", type=Path, default=Path(".yarimasune_cache"), help="Directory for official repo & weights.")
    cal.add_argument("--max-steps", type=int, default=120, help="Max codec frames per calibration prompt.")
    cal.set_defaults(func=cmd_calibrate)

    return p


def cmd_info(_args: argparse.Namespace) -> int:
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. Install with: pip install 'yarimasune[gpu]'")
        return 1

    if not torch.cuda.is_available():
        print("CUDA: unavailable (CPU only)")
        return 0

    n = torch.cuda.device_count()
    print(f"CUDA devices: {n}")
    caps = []
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        cap = (props.major, props.minor)
        caps.append(cap)
        print(f"  cuda:{i}  {props.name}  sm_{cap[0]}{cap[1]}  {props.total_memory / (1024**3):.2f} GiB")

    if n >= 2 and caps[0] == (7, 5) and caps[1] == (7, 5):
        print("Recommended backend: t4x2 (T4Engine, avg_k=144 with user-calibrated router.npz)")
    elif caps[0][0] >= 8:
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        rec = "256 experts (full)" if vram >= 42 else "avg_k=96 (with user-calibrated router.npz)"
        print(f"Recommended backend: single (YarimasuneEngine, {rec})")
    else:
        print("Recommended backend: single (YarimasuneEngine, block_experts dp4a)")
    return 0


def cmd_speak(args: argparse.Namespace) -> int:
    import torch

    from .base import NO_REFERENCE, Take, use_official_source
    from .calibrate import compute_nonuniform_keep, load_router_mass
    from .engine import YarimasuneEngine
    from .setup import fetch, read_wav, write_wav
    from .t4 import T4Engine

    if len(args.ref_wav) != len(args.ref_text):
        raise SystemExit("--ref-wav and --ref-text must be passed the same number of times")

    use_ref = len(args.ref_wav) > 0
    official_dir, weights_dir = fetch(args.cache_dir, for_inference=True, reference_audio=use_ref)
    use_official_source(official_dir)

    backend = args.backend
    if backend == "auto":
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n >= 2 and torch.cuda.get_device_capability(0) == (7, 5):
            backend = "t4x2"
        else:
            backend = "single"

    keep = None
    if args.router is not None:
        mass = load_router_mass(args.router)
        avg_k = args.avg_experts or (144 if backend == "t4x2" else 96)
        keep = compute_nonuniform_keep(mass, avg_k=avg_k)

    if backend == "t4x2":
        eng = T4Engine.load(weights_dir, keep_indices=keep)
    else:
        eng = YarimasuneEngine.load(weights_dir, precision="nvfp4", keep_indices=keep, device="cuda")

    voice = eng.voice([read_wav(p) for p in args.ref_wav], args.ref_text) if use_ref else NO_REFERENCE
    takes = [
        Take(
            text=args.text,
            voice=voice,
            seed=args.seed + i,
            instructions=args.instructions,
            cb_temp=args.cb_temp,
        )
        for i in range(args.takes)
    ]
    results = eng.generate_fast(takes)
    wavs = eng.decode_many([r["codes"] for r in results])
    if len(wavs) == 1:
        write_wav(args.out, wavs[0], 44100)
        print(f"Saved {args.out}")
    else:
        for i, wv in enumerate(wavs):
            out_i = args.out.with_name(f"{args.out.stem}_{i:02d}{args.out.suffix}")
            write_wav(out_i, wv, 44100)
            print(f"Saved {out_i}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .base import use_official_source
    from .calibrate import calibrate_router_mass, save_router_mass
    from .engine import YarimasuneEngine
    from .setup import fetch

    lines = [l.strip() for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        raise SystemExit(f"No prompts found in {args.prompts}")

    official_dir, weights_dir = fetch(args.cache_dir, for_inference=True, reference_audio=False)
    use_official_source(official_dir)
    eng = YarimasuneEngine.load(weights_dir, precision="nvfp4", keep_indices=None, device="cuda")
    mass = calibrate_router_mass(eng, lines, max_steps=args.max_steps)
    save_router_mass(args.out, mass, meta={"n_prompts": len(lines), "max_steps": args.max_steps})
    print(f"Saved router mass {mass.shape} -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
