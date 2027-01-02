"""Opt-in JAX PJRT plugin registration for Rime's bundled `rime_cuda` backend.

Registers `rime_cuda` lazily via `register_backend_factory(priority=-1, fail_quietly=True)` so
ordinary CPU and XLA CUDA processes never `dlopen` `librime_pjrt_cuda.so` or initialize a second
CUDA client unless `JAX_PLATFORMS` (or `jax_platform_name`) explicitly requests `rime_cuda`.
`jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` loads the library on
demand for deviceless ahead-of-time compilation with no GPU driver installed.
"""

from __future__ import annotations

import functools
import json
import threading
from importlib.util import find_spec
from pathlib import Path
from typing import Any

_PLUGIN_NAME = "rime_cuda"
_load_lock = threading.Lock()
_c_api: Any | None = None


def _register_custom_call_target(
    api: Any, name: str | bytes, fn: Any, _platform: str = _PLUGIN_NAME, api_version: int = 0, traits: int = 0,
) -> None:
    from ._rime import _pjrt_register_call

    bundle = fn if isinstance(fn, dict) else {"execute": fn}
    handlers = [bundle.get(stage) for stage in ("instantiate", "prepare", "initialize", "execute", "record")]
    _pjrt_register_call(api, name.encode() if isinstance(name, str) else name, int(api_version), int(traits), handlers)


def _register_custom_type(api: Any, type_name: str, registration: dict[str, Any]) -> None:
    from ._rime import _pjrt_register_type

    _pjrt_register_type(api, type_name, registration["type_id"], registration.get("type_info"))


def _wire_ffi_extensions(c_api: Any) -> None:
    from jax._src.lib import xla_client
    from jaxlib import plugin_support

    cuda_ext = plugin_support.import_from_plugin("cuda", "cuda_plugin_extension")
    if cuda_ext is None and any(find_spec(pkg) for pkg in ("jax_cuda13_plugin", "jax_cuda12_plugin")):
        raise ImportError("installed CUDA plugin did not provide a compatible cuda_plugin_extension")
    xla_client.register_custom_type_handler(_PLUGIN_NAME, functools.partial(_register_custom_type, c_api))
    xla_client.register_custom_call_handler(_PLUGIN_NAME, functools.partial(_register_custom_call_target, c_api))
    if cuda_ext is not None:
        for name, value in cuda_ext.ffi_types().items():
            xla_client.register_custom_type(name, value, platform=_PLUGIN_NAME)
        for name, value in cuda_ext.ffi_handlers().items():
            xla_client.register_custom_call_target(name, value, platform=_PLUGIN_NAME, api_version=1)


def _plugin_build() -> str:
    """Returns the bundled `librime_pjrt_cuda.so` build digest from `parts.json` (which covers
    `CARGO_PKG_VERSION`, all transitive Rust sources, and this module) without loading any `.so`."""
    parts_path = Path(__file__).with_name("parts.json")
    data = json.loads(parts_path.read_text(encoding="utf-8"))
    digest = data["files"]["librime_pjrt_cuda.so"]
    if not isinstance(digest, str) or not digest:
        raise RuntimeError(f"missing librime_pjrt_cuda.so build digest in {parts_path}")
    return digest


def _load_c_api() -> Any:
    global _c_api
    if _c_api is not None:
        return _c_api
    with _load_lock:
        if _c_api is not None:
            return _c_api
        from jax._src.lib import _profiler, xla_client

        lib_path = str(Path(__file__).with_name("librime_pjrt_cuda.so"))
        c_api = xla_client.load_pjrt_plugin_dynamically(_PLUGIN_NAME, lib_path)
        _profiler.register_plugin_profiler(c_api)
        _wire_ffi_extensions(c_api)
        _c_api = c_api
        return c_api


def _rime_cuda_requested() -> bool:
    from jax._src import config, xla_bridge as xb

    platforms = config.jax_platforms.value
    if platforms and any(p.strip() == _PLUGIN_NAME for p in platforms.split(",")):
        return True
    platform_name = getattr(xb, "_PLATFORM_NAME", None)
    return platform_name is not None and platform_name.value == _PLUGIN_NAME


def _make_client() -> Any:
    if not _rime_cuda_requested():
        raise RuntimeError(
            "rime_cuda is opt-in; set JAX_PLATFORMS=rime_cuda to select it."
        )
    from jax._src import xla_bridge as xb

    _load_c_api()
    return xb.make_pjrt_c_api_client(_PLUGIN_NAME)


def _make_topology(topology_name: str = "", **kwargs: Any) -> Any:
    from jax._src.lib import xla_client

    c_api = _load_c_api()
    if not xla_client.pjrt_plugin_initialized(_PLUGIN_NAME):
        xla_client.initialize_pjrt_plugin(_PLUGIN_NAME)
    return xla_client.make_c_api_device_topology(c_api, topology_name, **kwargs)


def initialize() -> None:
    from jax._src import xla_bridge as xb

    xb.register_backend_factory(
        _PLUGIN_NAME,
        _make_client,
        priority=-1,
        fail_quietly=True,
        experimental=False,
        make_topology=_make_topology,
        build=_plugin_build(),
    )
