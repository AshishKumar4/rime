"""Opt-in JAX PJRT plugin registration for Rime's bundled `rime_cuda` backend.

Registers `rime_cuda` lazily via `register_backend_factory(priority=-1, fail_quietly=True)` so
ordinary CPU and XLA CUDA processes never `dlopen` `librime_pjrt_cuda.so` or initialize a second
CUDA client unless `JAX_PLATFORMS` (or `jax_platform_name`) explicitly requests `rime_cuda`.
`jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` loads the library on
demand for deviceless ahead-of-time compilation with no GPU driver installed.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

_PLUGIN_NAME = "rime_cuda"
_load_lock = threading.Lock()
_c_api: Any | None = None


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
