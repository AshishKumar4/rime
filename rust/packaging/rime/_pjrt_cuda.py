"""Opt-in JAX PJRT plugin registration for Rime's bundled `rime_cuda` backend.

Registers `rime_cuda` lazily via `register_backend_factory(priority=-1, fail_quietly=True)` so
ordinary CPU and XLA CUDA processes never `dlopen` `librime_pjrt_cuda.so` or initialize a second
CUDA client unless `JAX_PLATFORMS` (or `jax_platform_name`) explicitly requests `rime_cuda`.
`jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` loads the library on
demand for deviceless ahead-of-time compilation with no GPU driver installed.
"""

from __future__ import annotations

import ctypes
import functools
import json
import threading
from pathlib import Path
from typing import Any

_PLUGIN_NAME = "rime_cuda"
_PJRT_EXT_GPU_CUSTOM_CALL = 0
_PJRT_EXT_FFI = 5
_load_lock = threading.Lock()
_c_api: Any | None = None


class _PjrtExtensionBase(ctypes.Structure):
    pass


_PjrtExtensionBase._fields_ = [
    ("struct_size", ctypes.c_size_t),
    ("type", ctypes.c_int),
    ("next", ctypes.POINTER(_PjrtExtensionBase)),
]


class _PjrtApiHeader(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.POINTER(_PjrtExtensionBase)),
    ]


class _PjrtGpuRegisterCustomCallArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("function_name", ctypes.c_char_p),
        ("function_name_size", ctypes.c_size_t),
        ("api_version", ctypes.c_int),
        ("handler_instantiate", ctypes.c_void_p),
        ("handler_prepare", ctypes.c_void_p),
        ("handler_initialize", ctypes.c_void_p),
        ("handler_execute", ctypes.c_void_p),
        ("traits", ctypes.c_uint32),
        ("handler_record", ctypes.c_void_p),
    ]


_REGISTER_CUSTOM_CALL_FN = ctypes.CFUNCTYPE(
    ctypes.c_void_p, ctypes.POINTER(_PjrtGpuRegisterCustomCallArgs)
)


class _PjrtGpuCustomCallExt(ctypes.Structure):
    _fields_ = [
        ("base", _PjrtExtensionBase),
        ("custom_call", _REGISTER_CUSTOM_CALL_FN),
        ("custom_call_handles_traits", ctypes.c_bool),
        ("custom_call_handles_record", ctypes.c_bool),
    ]


class _PjrtFfiTypeInfo(ctypes.Structure):
    _fields_ = [
        ("deleter", ctypes.c_void_p),
        ("serialize", ctypes.c_void_p),
        ("deserialize", ctypes.c_void_p),
    ]


class _PjrtFfiTypeRegisterArgs(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("type_name", ctypes.c_char_p),
        ("type_name_size", ctypes.c_size_t),
        ("type_id", ctypes.c_int64),
        ("type_info", ctypes.POINTER(_PjrtFfiTypeInfo)),
    ]


_TYPE_REGISTER_FN = ctypes.CFUNCTYPE(
    ctypes.c_void_p, ctypes.POINTER(_PjrtFfiTypeRegisterArgs)
)


class _PjrtFfiExt(ctypes.Structure):
    _fields_ = [
        ("base", _PjrtExtensionBase),
        ("type_register", _TYPE_REGISTER_FN),
        ("user_data_add", ctypes.c_void_p),
        ("register_handler", ctypes.c_void_p),
    ]


class _XlaFfiTypeInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


def _capsule_ptr(obj: Any) -> int:
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ctypes.py_object]
    get_name.restype = ctypes.c_char_p
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_ptr.restype = ctypes.c_void_p
    ptr = get_ptr(obj, get_name(obj))
    if not ptr:
        raise ValueError("expected a non-null PyCapsule")
    return int(ptr)


def _find_extension(c_api_ptr: int, ext_type: int) -> ctypes.POINTER(_PjrtExtensionBase) | None:
    hdr = _PjrtApiHeader.from_address(c_api_ptr)
    cur = hdr.extension_start
    while cur:
        if cur.contents.type == ext_type:
            return cur
        cur = cur.contents.next
    return None


def _check_pjrt_error(c_api_ptr: int, err_ptr: int | None) -> None:
    if not err_ptr:
        return
    # PJRT_Error starts with `const PJRT_Error_FunctionTable* vtable`:
    # struct_size (0), instance_size (1), extension_start (2), destroy (3), message (4), get_code (5).
    vtable = ctypes.c_void_p.from_address(err_ptr).value
    destroy_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(ctypes.c_void_p.from_address(vtable + 3 * ctypes.sizeof(ctypes.c_void_p)).value)
    msg_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t))(
        ctypes.c_void_p.from_address(vtable + 4 * ctypes.sizeof(ctypes.c_void_p)).value
    )
    msg_ptr = ctypes.c_void_p()
    msg_len = ctypes.c_size_t()
    msg_fn(err_ptr, ctypes.byref(msg_ptr), ctypes.byref(msg_len))
    msg = ctypes.string_at(msg_ptr.value, msg_len.value).decode("utf-8", errors="replace") if msg_ptr.value else "PJRT error"
    destroy_fn(err_ptr)
    raise RuntimeError(f"rime_cuda PJRT extension error: {msg}")


def _register_custom_call_target(
    c_api_ptr: int,
    name: str | bytes,
    fn: Any,
    _platform: str = _PLUGIN_NAME,
    api_version: int = 0,
    traits: int = 0,
) -> None:
    ext_ptr = _find_extension(c_api_ptr, _PJRT_EXT_GPU_CUSTOM_CALL)
    if ext_ptr is None:
        raise RuntimeError("rime_cuda plugin does not expose PJRT_Gpu_Custom_Call extension")
    ext = ctypes.cast(ext_ptr, ctypes.POINTER(_PjrtGpuCustomCallExt)).contents
    name_bytes = name.encode("utf-8") if isinstance(name, str) else bytes(name)
    args = _PjrtGpuRegisterCustomCallArgs()
    args.struct_size = ctypes.sizeof(_PjrtGpuRegisterCustomCallArgs)
    args.function_name = name_bytes
    args.function_name_size = len(name_bytes)
    args.api_version = int(api_version)
    args.traits = int(traits)
    if isinstance(fn, dict):
        if "instantiate" in fn:
            args.handler_instantiate = _capsule_ptr(fn["instantiate"])
        if "prepare" in fn:
            args.handler_prepare = _capsule_ptr(fn["prepare"])
        if "initialize" in fn:
            args.handler_initialize = _capsule_ptr(fn["initialize"])
        if "execute" in fn:
            args.handler_execute = _capsule_ptr(fn["execute"])
        if "record" in fn:
            args.handler_record = _capsule_ptr(fn["record"])
    else:
        args.handler_execute = _capsule_ptr(fn)
    err = ext.custom_call(ctypes.byref(args))
    _check_pjrt_error(c_api_ptr, err)


def _register_custom_type(c_api_ptr: int, type_name: str, type_reg: dict[str, Any]) -> None:
    ext_ptr = _find_extension(c_api_ptr, _PJRT_EXT_FFI)
    if ext_ptr is None:
        raise RuntimeError("rime_cuda plugin does not expose PJRT_FFI_Extension")
    ext = ctypes.cast(ext_ptr, ctypes.POINTER(_PjrtFfiExt)).contents
    type_id_ptr = _capsule_ptr(type_reg["type_id"])
    type_id_cell = ctypes.c_int64.from_address(type_id_ptr)
    deleter = 0
    if "type_info" in type_reg:
        info_ptr = _capsule_ptr(type_reg["type_info"])
        deleter = _XlaFfiTypeInfo.from_address(info_ptr).deleter or 0
    pjrt_info = _PjrtFfiTypeInfo(deleter=deleter, serialize=0, deserialize=0)
    name_bytes = type_name.encode("utf-8")
    args = _PjrtFfiTypeRegisterArgs()
    args.struct_size = ctypes.sizeof(_PjrtFfiTypeRegisterArgs)
    args.type_name = name_bytes
    args.type_name_size = len(name_bytes)
    args.type_id = type_id_cell.value
    args.type_info = ctypes.pointer(pjrt_info)
    err = ext.type_register(ctypes.byref(args))
    _check_pjrt_error(c_api_ptr, err)
    type_id_cell.value = args.type_id


def _wire_ffi_extensions(c_api: Any) -> None:
    from jax._src.lib import xla_client

    c_api_ptr = _capsule_ptr(c_api)
    xla_client.register_custom_type_handler(
        _PLUGIN_NAME, functools.partial(_register_custom_type, c_api_ptr)
    )
    xla_client.register_custom_call_handler(
        _PLUGIN_NAME, functools.partial(_register_custom_call_target, c_api_ptr)
    )
    try:
        from jaxlib import plugin_support

        cuda_ext = plugin_support.import_from_plugin("cuda", "cuda_plugin_extension", check_version=False)
    except Exception:
        cuda_ext = None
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
