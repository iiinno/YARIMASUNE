"""YARIMASUNE: Fast, lightweight NVFP4 inference engine for Zyphra/ZONOS3-Small."""

from __future__ import annotations

from importlib import import_module

__version__ = "0.1.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    "Cache": (".base", "Cache"),
    "NO_REFERENCE": (".base", "NO_REFERENCE"),
    "SmallEngine": (".base", "SmallEngine"),
    "Take": (".base", "Take"),
    "Voice": (".base", "Voice"),
    "use_official_source": (".base", "use_official_source"),
    "YarimasuneBackbone": (".engine", "YarimasuneBackbone"),
    "YarimasuneEngine": (".engine", "YarimasuneEngine"),
    "compute_nonuniform_keep": (".calibrate", "compute_nonuniform_keep"),
    "SplitBackbone": (".t4", "SplitBackbone"),
    "T4Backbone": (".t4", "SplitBackbone"),
    "T4Engine": (".t4", "T4Engine"),
    "fetch": (".setup", "fetch"),
    "read_wav": (".setup", "read_wav"),
    "write_wav": (".setup", "write_wav"),
}

__all__ = [*sorted(_EXPORTS), "__version__"]


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'yarimasune' has no attribute {name!r}")
    mod_name, attr = target
    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val
