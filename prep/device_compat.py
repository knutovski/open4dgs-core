"""Device selection shared by prep scripts (macOS port).

``auto`` picks CUDA, then Apple MPS, then CPU. A request for an unavailable
CUDA device falls back the same way with a warning instead of failing, so the
same commands run on NVIDIA hosts (unchanged) and on Apple Silicon.
"""
from __future__ import annotations

import os
import sys

import torch


def _mps() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def resolve_device(name: str | None = "auto") -> str:
    name = (name or "auto").strip()
    env = os.environ.get("TRIGS_DEVICE", "").strip()
    if name == "auto" and env and env != "auto":
        name = env
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else ("mps" if _mps() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        fallback = "mps" if _mps() else "cpu"
        print(f"[device_compat] {name} requested but CUDA is unavailable; using {fallback}", file=sys.stderr)
        return fallback
    if name.startswith("mps") and not _mps():
        print("[device_compat] mps requested but unavailable; using cpu", file=sys.stderr)
        return "cpu"
    return name


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _mps():
        torch.mps.empty_cache()
