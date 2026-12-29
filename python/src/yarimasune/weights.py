"""Weights from a safetensors file to a GPU, without mapping the file."""

from __future__ import annotations

from collections import deque
import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch

PIECE = 32 << 20  # bytes of a pinned buffer that a file is read into


def on(device):
    """Triton starts its kernels on the current device."""
    return torch.cuda.device(device) if torch.device(device).type == "cuda" else contextlib.nullcontext()


class WeightFile:
    """A safetensors file whose tensors are read into pinned memory and sent to ``device`` from there, while the next
    piece is being read. ``safe_open`` maps the file: a page fault for every 4 KB, then a copy, then a copy of the driver.
    For one thread."""

    TYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn,
             "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8, "I8": torch.int8, "BOOL": torch.bool}

    def __init__(self, path: Path, device):
        self.file, self.device = open(path, "rb", buffering=0), torch.device(device)
        size = int.from_bytes(self.file.read(8), "little")
        self.tensors = {k: v for k, v in json.loads(self.file.read(size)).items() if k != "__metadata__"}
        self.start = 8 + size
        pinned = self.device.type == "cuda"
        self.pieces = deque((torch.empty(PIECE, dtype=torch.uint8, pin_memory=pinned), None) for _ in range(3 if pinned else 1))
        self.used = 0

    def __enter__(self) -> WeightFile:
        return self

    def __exit__(self, *error) -> None:
        for _, sent in self.pieces:
            if sent is not None:
                sent.synchronize()
        self.file.close()

    def _next_piece(self) -> None:
        piece, _ = self.pieces.popleft()
        self.pieces.append((piece, torch.cuda.current_stream(self.device).record_event() if self.device.type == "cuda" else None))
        if self.pieces[0][1] is not None:
            self.pieces[0][1].synchronize()
        self.used = 0

    def _send(self, at: int, to: torch.Tensor) -> None:
        """The bytes of the file from ``at`` on to the bytes ``to``."""
        done = 0
        while done < len(to):
            if self.used == PIECE:
                self._next_piece()
            part = self.pieces[0][0][self.used: self.used + len(to) - done]
            got = os.preadv(self.file.fileno(), [part.numpy()], self.start + at + done)
            if not got:
                raise EOFError(f"{self.file.name} ends inside a tensor")
            to[done: done + got].copy_(part[:got], non_blocking=True)
            self.used, done = self.used + got, done + got

    def read(self, name: str, keep: np.ndarray | None = None) -> torch.Tensor:
        """A tensor, or its rows ``keep`` (sorted); rows that follow each other are read at once."""
        info = self.tensors[name]
        (begin, end), (rows, *shape) = info["data_offsets"], info["shape"] or [1]
        runs = [(0, rows)] if keep is None else [
            (int(run[0]), len(run)) for run in np.split(keep, np.flatnonzero(np.diff(keep) != 1) + 1)]
        out = torch.empty(sum(n for _, n in runs), *shape, dtype=self.TYPES[info["dtype"]], device=self.device)
        flat, size, done = out.flatten().view(torch.uint8), (end - begin) // rows, 0
        for first, n in runs:
            self._send(begin + first * size, flat[done: done + n * size])
            done += n * size
        return out if info["shape"] else out[0]
