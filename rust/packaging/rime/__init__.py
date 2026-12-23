"""Standalone Python package for Rime, backed by its package-private `_rime` abi3-py312 extension."""

import importlib as _importlib
import sys as _sys

_native = _importlib.import_module("._rime", __name__)
_mod_name = f"{__name__}._rime"
if _sys.modules.get(_mod_name) is not _native:
    raise ImportError(
        f"expected package-private module {_mod_name!r}, got {getattr(_native, '__name__', None)!r}"
    )

for _name in dir(_native):
    if _name.startswith("__"):
        continue
    _obj = getattr(_native, _name)
    if isinstance(_obj, type) and getattr(_obj, "__module__", None) == "_rime":
        _obj.__module__ = _mod_name
    globals()[_name] = _obj

__version__: str = str(_native.RIME_CORE_VERSION)
__all__ = sorted(k for k in globals() if not k.startswith("_"))
