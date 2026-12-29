"""公式の checkout の `zonos3` を、Hopper 世代の GPU がない PC でも import できるようにする。"""
import functools
import importlib.abc
import importlib.machinery
import sys
import types
from unittest.mock import MagicMock

HOPPER_PACKAGES = ("cutlass", "quack", "flash_attn", "cuda", "tvm_ffi")


def _no_kernel(*args, **kwargs):
    raise RuntimeError("Hopper 用のカーネルが呼ばれた")


class _Stub(types.ModuleType):
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        # この2つが MagicMock だと、カーネルの呼び出しが素通りして出力が未初期化のまま残る。
        return {"jit_cache": functools.cache, "compile": _no_kernel}.get(name) or MagicMock()


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in HOPPER_PACKAGES:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        pass


def use_official_source(path):
    """Hopper 用のパッケージを呼べないスタブに置き換えて、`path` の `zonos3` を import できるようにする。"""
    sys.meta_path.insert(0, _StubFinder())
    sys.path.insert(0, str(path))
