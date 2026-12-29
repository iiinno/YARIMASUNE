"""Download official Zyphra/ZONOS3-Small source & weights (Apache-2.0) and read/write 16-bit mono WAVs."""

from __future__ import annotations

from pathlib import Path
import subprocess
import wave

OFFICIAL = ("https://github.com/Zyphra/ZONOS3-Small", "afdf4d000d1423b11fca777fa0a9ed2958ef740c", "official")
WEIGHTS = ("Zyphra/ZONOS3-Small", "39209811e793187767dc8cd633aee2314c5b44ae")
SPEAK = (
    "config.json",
    "tokenizer.json",
    "lm_dense.safetensors",
    "lm_experts_nvfp4.safetensors",
    "codec_decoder.safetensors",
)
REFERENCE = ("refcomp.safetensors", "wave_encoder.safetensors")
FILES = (*SPEAK, *REFERENCE, "codec_encoder.safetensors", "teacher.safetensors")


def fetch(
    root: str | Path,
    for_inference: bool = True,
    reference_audio: bool = True,
    weights_repo: str = WEIGHTS[0],
    weights_revision: str | None = WEIGHTS[1],
) -> tuple[Path, Path]:
    """Ensure the pinned official ``Zyphra/ZONOS3-Small`` checkout and weight symlinks exist under ``root``.

    Returns ``(official_repo_dir, weights_dir)``.
    ``for_inference=True`` skips ~3.8 GB of training-only files (``codec_encoder`` and ``teacher``).
    Set ``reference_audio=False`` when loading only pre-encoded voice prefixes.
    """
    from huggingface_hub import hf_hub_download

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    url, commit, name = OFFICIAL
    official_dir = root / name
    if not official_dir.exists():
        subprocess.run(["git", "clone", "-q", url, str(official_dir)], check=True)
        subprocess.run(["git", "-C", str(official_dir), "checkout", "-q", commit], check=True)

    weights_dir = root / "weights"
    weights_dir.mkdir(exist_ok=True)
    needed = (*SPEAK, *(REFERENCE if reference_audio else ())) if for_inference else FILES
    for fname in needed:
        dst = weights_dir / fname
        if not dst.exists():
            dst.symlink_to(hf_hub_download(weights_repo, f"zonos3/{fname}", revision=weights_revision))
    return official_dir, weights_dir


def read_wav(path: str | Path):
    """Read a 16-bit PCM WAV as ``(float32 torch.Tensor in [-1, 1], sample_rate)``."""
    import numpy as np
    import torch

    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM WAV, got {w.getsampwidth() * 8}-bit")
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        channels = w.getnchannels()
        if channels > 1:
            raw = raw.reshape(-1, channels).mean(axis=1)
        return torch.from_numpy(raw), w.getframerate()


def write_wav(path: str | Path, x, rate: int = 44100) -> None:
    """Write a mono float tensor or ndarray to a 16-bit PCM WAV."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(x, "detach"):
        arr = x.detach().float().cpu().numpy()
    else:
        arr = np.asarray(x, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((arr * 32767.0).astype(np.int16).tobytes())
