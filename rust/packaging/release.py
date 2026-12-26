"""Deterministic standalone release packager for `AshishKumar4/rime`.

Builds two reproducible artifacts from `[workspace.package].version` in `rust/Cargo.toml`:
1. `wheel`: PEP 427 `cp312-abi3` compiled wheel (`rime-<pep440>-cp312-abi3-<plat>.whl`) owning
   package-private `rime/_rime.abi3.so`/`.pyd` (zero collision with `dewml`'s top-level `_rime`),
   package-relative `rime/__init__.pyi` + `rime/_rime.pyi`, Apache-2.0 + HiGHS MIT license notices
   with Metadata 2.4 `License-File` entries, pure-Python ELF/Mach-O/PE export & arch checks plus
   `auditwheel` policy verification for `manylinux_*` targets, exact SHA-256 `RECORD`, and PEP 658
   `.metadata` + `.sha256` sidecars for `pypi.dewml.dev`.
2. `xla-archive`: Bzlmod `@rime_xla` staticlib tarball (`rime_xla-<ver>-<triple>.tar.gz`) built via
   Cargo `--target <triple> --message-format=json-render-diagnostics`, verified for archive member
   architecture and exported C ABI symbols, staged and optionally C++17 `--smoke-link`ed BEFORE
   atomically publishing the tarball, `.sha256`, and Bazel SRI `.sri` sidecars.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parts import runtime_names, table_bytes  # noqa: E402  (beside this script, which runs as a file)

_FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
_PYTHON_ABI_TAG = "cp312-abi3"
_C_ABI_DECL_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_* \t]+?[ \t]+(rime_xla_[a-z0-9_]+)[ \t]*\(",
    re.MULTILINE,
)


def required_c_abi_symbols(repo_root: Path) -> frozenset[str]:
    """Derives the required `librime_xla` C ABI export set directly from `include/rime_xla.h`."""
    header = repo_root / "rust" / "crates" / "rime-xla" / "include" / "rime_xla.h"
    stripped = re.sub(
        r"/\*.*?\*/|//[^\n]*", "", header.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    syms = frozenset(_C_ABI_DECL_RE.findall(stripped))
    if not syms:
        raise ValueError(f"no rime_xla_* C ABI declarations found in {header}")
    return syms
_ELF_MACHINE_BY_ARCH = {"x86_64": 62, "aarch64": 183}
_MACHO_CPUTYPE_BY_ARCH = {"x86_64": 0x01000007, "arm64": 0x0100000C, "aarch64": 0x0100000C}
_PE_MACHINE_BY_ARCH = {"amd64": 0x8664, "x86_64": 0x8664, "arm64": 0xAA64, "aarch64": 0xAA64}
_BZLMOD_VER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)?$")
_TRIPLE_RE = re.compile(r"^[A-Za-z0-9_]+-[A-Za-z0-9_]+-[A-Za-z0-9_]+(?:-[A-Za-z0-9_.]+)?$")
_PLAT_TAG_RE = re.compile(r"^[A-Za-z0-9_]+$")
_GLIBC_VER_RE = re.compile(r"^([0-9]+)\.([0-9]+)$")
_MANYLINUX_LEGACY = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}

_SMOKE_DLOPEN_CPP = r"""
#include <cassert>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include "rime_xla.h"
#include "rime_xla_wire.hpp"

int main(int argc, char** argv) {
  assert(argc == 2);
  void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::cerr << "dlopen failed: " << dlerror() << "\n";
    return 1;
  }
  rime::xla_wire::RimeXlaApi api;
  api.abi_version = reinterpret_cast<uint32_t (*)(void)>(dlsym(handle, "rime_xla_abi_version"));
  api.plan_region = reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
      dlsym(handle, "rime_xla_plan_region"));
  api.compile_kernel =
      reinterpret_cast<int32_t (*)(const uint8_t*, size_t, RimeXlaBuf*, RimeXlaBuf*)>(
          dlsym(handle, "rime_xla_compile_kernel"));
  api.free_buf = reinterpret_cast<void (*)(RimeXlaBuf)>(dlsym(handle, "rime_xla_free_buf"));
  assert(api.valid());
  assert(api.abi_version() == RIME_XLA_ABI_VERSION);
  assert(dlsym(handle, "rime_xla_cubin_cache_get") != nullptr);
  assert(dlsym(handle, "rime_xla_cubin_cache_put") != nullptr);
  assert(dlsym(handle, "rime_xla_rewrite_computation") != nullptr);

  // Verify RTLD_NOLOAD locates the already-loaded library by its unversioned SONAME.
  void* noload = dlopen("librime_xla.so", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  assert(noload == handle);

  rime::xla_wire::RegionPlanRequest req;
  req.composite_name = "rime.gemm";
  req.composite_version = 1;
  req.target.sm_major = 9;
  req.target.sm_minor = 0;
  req.target.arch_suffix = rime::xla_wire::ArchSuffix::kAccelerated;
  req.operands = {
      {rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}},
      {rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}},
  };
  req.results = {{rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}}};
  req.attrs = {};

  rime::xla_wire::RegionPlanResponse plan;
  std::string err;
  assert(rime::xla_wire::PlanRegion(api, req, plan, err) == RIME_XLA_STATUS_OK);
  assert(plan.custom_call_target == RIME_XLA_CUSTOM_CALL_TARGET);

  rime::xla_wire::CompileKernelRequest creq;
  creq.backend_config = plan.backend_config;
  creq.target = req.target;
  creq.operands = req.operands;
  creq.results = req.results;
  rime::xla_wire::CompileKernelResponse kresp;
  assert(rime::xla_wire::CompileKernel(api, creq, kresp, err) == RIME_XLA_STATUS_OK);
  assert(kresp.launches.size() == 1);
  assert(!kresp.launches[0].entry_symbol.empty() && !kresp.launches[0].payload_bytes.empty());

  rime::xla_wire::RegionPlanRequest rows_req;
  rows_req.composite_name = "rime.swiglu";
  rows_req.composite_version = 1;
  rows_req.target = req.target;
  rows_req.operands = {{rime::xla_wire::Dtype::kBf16, {64, 256}, {1, 0}}};
  rows_req.results = {{rime::xla_wire::Dtype::kBf16, {64, 128}, {1, 0}}};
  rows_req.attrs = {{"layout", std::string("packed")}, {"backward", false}};
  rime::xla_wire::RegionPlanResponse rows_plan;
  assert(rime::xla_wire::PlanRegion(api, rows_req, rows_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest rows_creq;
  rows_creq.backend_config = rows_plan.backend_config;
  rows_creq.target = rows_req.target;
  rows_creq.operands = rows_req.operands;
  rows_creq.results = rows_req.results;
  rime::xla_wire::CompileKernelResponse rows_kresp;
  assert(rime::xla_wire::CompileKernel(api, rows_creq, rows_kresp, err) == RIME_XLA_STATUS_OK);
  assert(rows_kresp.launches.size() == 1);
  assert(rows_kresp.launches[0].arg_bindings.size() == 4);

  std::cout << "RIME_XLA_DLOPEN_OK:" << kresp.launches[0].entry_symbol << "\n";
  return 0;
}
"""

_SMOKE_CPP = r"""
#include <cassert>
#include <iostream>
#include <string>
#include "rime_xla.h"
#include "rime_xla_wire.hpp"

int main() {
  assert(rime_xla_abi_version() == RIME_XLA_ABI_VERSION);
  rime::xla_wire::RegionPlanRequest req;
  req.composite_name = "rime.gemm";
  req.composite_version = 1;
  req.target.sm_major = 9;
  req.target.sm_minor = 0;
  req.target.arch_suffix = rime::xla_wire::ArchSuffix::kAccelerated;
  req.operands = {
      {rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}},
      {rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}},
  };
  req.results = {{rime::xla_wire::Dtype::kBf16, {128, 128}, {1, 0}}};
  req.attrs = {};

  rime::xla_wire::RegionPlanResponse plan;
  std::string err;
  assert(rime::xla_wire::PlanRegion(req, plan, err) == RIME_XLA_STATUS_OK);
  assert(plan.custom_call_target == RIME_XLA_CUSTOM_CALL_TARGET);

  rime::xla_wire::CompileKernelRequest creq;
  creq.backend_config = plan.backend_config;
  creq.target = req.target;
  creq.operands = req.operands;
  creq.results = req.results;
  rime::xla_wire::CompileKernelResponse kresp;
  assert(rime::xla_wire::CompileKernel(creq, kresp, err) == RIME_XLA_STATUS_OK);
  assert(kresp.launches.size() == 1);
  assert(!kresp.launches[0].entry_symbol.empty() && !kresp.launches[0].payload_bytes.empty());

  rime::xla_wire::RegionPlanRequest rows_req;
  rows_req.composite_name = "rime.swiglu";
  rows_req.composite_version = 1;
  rows_req.target = req.target;
  rows_req.operands = {{rime::xla_wire::Dtype::kBf16, {64, 256}, {1, 0}}};
  rows_req.results = {{rime::xla_wire::Dtype::kBf16, {64, 128}, {1, 0}}};
  rows_req.attrs = {{"layout", std::string("packed")}, {"backward", false}};
  rime::xla_wire::RegionPlanResponse rows_plan;
  assert(rime::xla_wire::PlanRegion(rows_req, rows_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest rows_creq;
  rows_creq.backend_config = rows_plan.backend_config;
  rows_creq.target = rows_req.target;
  rows_creq.operands = rows_req.operands;
  rows_creq.results = rows_req.results;
  rime::xla_wire::CompileKernelResponse rows_kresp;
  assert(rime::xla_wire::CompileKernel(rows_creq, rows_kresp, err) == RIME_XLA_STATUS_OK);
  assert(rows_kresp.launches.size() == 1);
  assert(rows_kresp.launches[0].arg_bindings.size() == 4);
  assert(rows_kresp.launches[0].arg_bindings[2].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(rows_kresp.launches[0].arg_bindings[2].value == 64);
  assert(rows_kresp.launches[0].arg_bindings[3].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(rows_kresp.launches[0].arg_bindings[3].value == 128);

  rime::xla_wire::RegionPlanRequest bq_req;
  bq_req.composite_name = "rime.block_quantize";
  bq_req.composite_version = 1;
  bq_req.target = req.target;
  bq_req.operands = {{rime::xla_wire::Dtype::kBf16, {128, 256}, {1, 0}}};
  bq_req.results = {
      {rime::xla_wire::Dtype::kF8E4M3Fn, {128, 256}, {1, 0}},
      {rime::xla_wire::Dtype::kU8, {128, 8}, {1, 0}},
  };
  bq_req.attrs = {{"format", std::string("mxfp8")}};
  rime::xla_wire::RegionPlanResponse bq_plan;
  assert(rime::xla_wire::PlanRegion(bq_req, bq_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest bq_creq;
  bq_creq.backend_config = bq_plan.backend_config;
  bq_creq.target = bq_req.target;
  bq_creq.operands = bq_req.operands;
  bq_creq.results = bq_req.results;
  rime::xla_wire::CompileKernelResponse bq_kresp;
  assert(rime::xla_wire::CompileKernel(bq_creq, bq_kresp, err) == RIME_XLA_STATUS_OK);
  assert(bq_kresp.launches.size() == 1);
  assert(bq_kresp.launches[0].arg_bindings.size() == 5);
  assert(bq_kresp.launches[0].arg_bindings[3].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(bq_kresp.launches[0].arg_bindings[3].value == 128);
  assert(bq_kresp.launches[0].arg_bindings[4].kind == rime::xla_wire::KernelArgBindingKind::kScalarU32);
  assert(bq_kresp.launches[0].arg_bindings[4].value == 256);

  rime::xla_wire::RegionPlanRequest attn_req;
  attn_req.composite_name = "rime.attention";
  attn_req.composite_version = 1;
  attn_req.target = req.target;
  attn_req.operands = {
      {rime::xla_wire::Dtype::kBf16, {4, 256, 64}, {2, 1, 0}},
      {rime::xla_wire::Dtype::kBf16, {4, 256, 64}, {2, 1, 0}},
      {rime::xla_wire::Dtype::kBf16, {4, 256, 64}, {2, 1, 0}},
  };
  attn_req.results = {
      {rime::xla_wire::Dtype::kF32, {4, 256, 64}, {2, 1, 0}},
      {rime::xla_wire::Dtype::kF32, {4, 256}, {1, 0}},
      {rime::xla_wire::Dtype::kF32, {4, 256}, {1, 0}},
  };
  attn_req.attrs = {
      {"direction", std::string("forward")},
      {"mask", std::string("causal")},
      {"block_q", int64_t{64}},
      {"block_kv", int64_t{64}},
      {"head_dim", int64_t{64}},
      {"scale", double{0.125}},
  };
  rime::xla_wire::RegionPlanResponse attn_plan;
  assert(rime::xla_wire::PlanRegion(attn_req, attn_plan, err) == RIME_XLA_STATUS_OK);
  rime::xla_wire::CompileKernelRequest attn_creq;
  attn_creq.backend_config = attn_plan.backend_config;
  attn_creq.target = attn_req.target;
  attn_creq.operands = attn_req.operands;
  attn_creq.results = attn_req.results;
  rime::xla_wire::CompileKernelResponse attn_kresp;
  assert(rime::xla_wire::CompileKernel(attn_creq, attn_kresp, err) == RIME_XLA_STATUS_OK);
  assert(attn_kresp.launches.size() == 1);
  assert(attn_kresp.launches[0].tma_descriptors.size() == 3);
  assert(attn_kresp.launches[0].tma_descriptors[0].rank == 3);
  assert(attn_kresp.launches[0].tma_descriptors[0].element_byte_width == 2);
  assert(attn_kresp.launches[0].tma_descriptors[0].global_dims[0] == 64);
  assert(attn_kresp.launches[0].tma_descriptors[0].global_dims[1] == 256);
  assert(attn_kresp.launches[0].tma_descriptors[0].global_dims[2] == 4);

  // Stage 5 C++ <-> Rust GraphRewriteRequest ("RXGW") -> GraphRewriteResponse ("RXGR") smoke:
  // fuse a plain HLO matmul + bias + SiLU into hooked `rime.gemm` and plan+compile it!
  rime::xla_wire::GraphRewriteRequest rw_req;
  rw_req.target = req.target;
  rw_req.values = {
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {256, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kF32), {128, 256}},
      {static_cast<uint8_t>(rime::xla_wire::Dtype::kBf16), {128, 256}},
  };
  {
    rime::xla_wire::GraphNode p0; p0.id = 0; p0.tag = rime::xla_wire::GraphOpTag::kParameter; p0.param_or_dim = 0; p0.results = {0};
    rime::xla_wire::GraphNode p1; p1.id = 1; p1.tag = rime::xla_wire::GraphOpTag::kParameter; p1.param_or_dim = 1; p1.results = {1};
    rime::xla_wire::GraphNode p2; p2.id = 2; p2.tag = rime::xla_wire::GraphOpTag::kParameter; p2.param_or_dim = 2; p2.results = {2};
    rime::xla_wire::GraphNode dot; dot.id = 3; dot.tag = rime::xla_wire::GraphOpTag::kDot; dot.lhs_contract = {1}; dot.rhs_contract = {0}; dot.operands = {0, 1}; dot.results = {3};
    rime::xla_wire::GraphNode bcast; bcast.id = 4; bcast.tag = rime::xla_wire::GraphOpTag::kBroadcast; bcast.axes = {1}; bcast.operands = {2}; bcast.results = {4};
    rime::xla_wire::GraphNode add; add.id = 5; add.tag = rime::xla_wire::GraphOpTag::kBinary; add.sub_op = static_cast<uint8_t>(rime::xla_wire::GraphBinaryOp::kAdd); add.operands = {3, 4}; add.results = {5};
    rime::xla_wire::GraphNode silu; silu.id = 6; silu.tag = rime::xla_wire::GraphOpTag::kUnary; silu.sub_op = static_cast<uint8_t>(rime::xla_wire::GraphUnaryOp::kSilu); silu.operands = {5}; silu.results = {6};
    rime::xla_wire::GraphNode cast; cast.id = 7; cast.tag = rime::xla_wire::GraphOpTag::kConvert; cast.operands = {6}; cast.results = {7};
    rw_req.nodes = {p0, p1, p2, dot, bcast, add, silu, cast};
  }
  rw_req.outputs = {7};
  rime::xla_wire::GraphRewriteResponse rw_resp;
  assert(rime::xla_wire::RewriteComputation(rw_req, rw_resp, err) == RIME_XLA_STATUS_OK);
  assert(rw_resp.replacements.size() == 1);
  assert(rw_resp.replacements[0].composite_name == "rime.gemm");
  assert(rw_resp.replacements[0].operands.size() == 3);
  std::cout << "RIME_XLA_SMOKE_OK:" << kresp.launches[0].entry_symbol << "\n";
  return 0;
}
"""


@dataclass(frozen=True, slots=True)
class WheelOutputs:
    wheel_path: Path
    metadata_path: Path
    sha256_path: Path
    sha256_hex: str


@dataclass(frozen=True, slots=True)
class ArchiveOutputs:
    archive_path: Path
    sha256_path: Path
    sri_path: Path
    sha256_hex: str
    sri_integrity: str


def normalize_wheel_version(raw: str) -> str:
    """Normalizes a Cargo semver or PEP 440 string (including local `+` tags) via `packaging`."""
    try:
        normalized = str(Version(raw.strip()))
    except InvalidVersion as exc:
        raise ValueError(f"invalid PEP 440 / wheel version: {raw!r}") from exc
    if "-" in normalized:
        raise ValueError(f"normalized wheel version must not contain '-': {normalized!r}")
    return normalized


def validate_bzlmod_version(raw: str) -> str:
    cleaned = raw.strip()
    if not _BZLMOD_VER_RE.fullmatch(cleaned):
        raise ValueError(f"invalid Bzlmod module version: {raw!r}")
    return cleaned


def _parse_glibc(glibc: str) -> tuple[int, int]:
    m = _GLIBC_VER_RE.fullmatch(glibc.strip())
    if m is None:
        raise ValueError(f"invalid glibc version (expected MAJOR.MINOR): {glibc!r}")
    return int(m.group(1)), int(m.group(2))


def _parse_manylinux_tag(tag: str) -> tuple[tuple[int, int], str] | None:
    m = re.fullmatch(r"manylinux_([0-9]+)_([0-9]+)_(x86_64|aarch64)", tag)
    if m is not None:
        return (int(m.group(1)), int(m.group(2))), m.group(3)
    m_leg = re.fullmatch(r"(manylinux(?:1|2010|2014))_(x86_64|aarch64)", tag)
    if m_leg is not None:
        return _MANYLINUX_LEGACY[m_leg.group(1)], m_leg.group(2)
    return None


def workspace_version(repo_root: Path) -> str:
    cargo_toml = repo_root / "rust" / "Cargo.toml"
    data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
    version = data.get("workspace", {}).get("package", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"missing [workspace.package].version in {cargo_toml}")
    return version.strip()


def _canonical_arch() -> str:
    machine = platform.machine().lower()
    arch_map = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}
    return arch_map.get(machine, machine)


def default_target_triple() -> str:
    arch = _canonical_arch()
    if sys.platform == "linux":
        return f"{arch}-unknown-linux-gnu"
    if sys.platform == "darwin":
        return f"{arch}-apple-darwin"
    if sys.platform == "win32":
        return f"{arch}-pc-windows-msvc"
    return f"{arch}-{sys.platform}"


def extension_filename_for_platform(plat_tag: str) -> str:
    return "_rime.pyd" if plat_tag.startswith("win_") else "_rime.abi3.so"


def _read_cstr(buf: bytes, start: int, limit: int) -> str:
    if start < 0 or start >= limit:
        return ""
    end = buf.find(b"\x00", start, limit)
    if end < 0:
        end = limit
    return buf[start:end].decode("ascii", errors="replace")


def _parse_elf64_info(
    data: bytes, *, allowed_e_types: tuple[int, ...], sym_section_type: int
) -> tuple[int, set[str]]:
    """Returns `(e_machine, defined_global_func_symbols)` for a 64-bit ELF object or shared lib."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] not in (1, 2):
        raise ValueError("not a 64-bit ELF binary")
    end = "<" if data[5] == 1 else ">"
    e_type, e_machine = struct.unpack_from(f"{end}HH", data, 16)
    if e_type not in allowed_e_types:
        raise ValueError(f"unexpected ELF e_type={e_type} (expected one of {allowed_e_types})")
    (e_shoff,) = struct.unpack_from(f"{end}Q", data, 40)
    e_shentsize, e_shnum = struct.unpack_from(f"{end}HH", data, 58)
    if e_shoff == 0 or e_shentsize < 64:
        raise ValueError("ELF section table missing or truncated")
    if e_shnum == 0 and e_shoff + e_shentsize <= len(data):
        (e_shnum,) = struct.unpack_from(f"{end}Q", data, e_shoff + 32)
    if e_shnum == 0 or e_shoff + e_shnum * e_shentsize > len(data):
        raise ValueError("ELF section table missing or truncated")

    sections: list[tuple[int, int, int, int, int, int]] = []
    shndx_tables: dict[int, tuple[int, int]] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_type, sh_flags = struct.unpack_from(f"{end}IQ", data, off + 4)
        sh_offset, sh_size, sh_link = struct.unpack_from(f"{end}QQI", data, off + 24)
        (sh_entsize,) = struct.unpack_from(f"{end}Q", data, off + 56)
        sections.append((sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_entsize))
        if sh_type == 18:  # SHT_SYMTAB_SHNDX
            if sh_offset + sh_size > len(data):
                raise ValueError("ELF SHT_SYMTAB_SHNDX section out of bounds")
            shndx_tables[sh_link] = (sh_offset, sh_size)

    exports: set[str] = set()
    for sec_i, (sh_type, _, sh_offset, sh_size, sh_link, sh_entsize) in enumerate(sections):
        if sh_type != sym_section_type:
            continue
        if sh_entsize < 24 or sh_link >= len(sections):
            continue
        _, _, str_off, str_size, _, _ = sections[sh_link]
        if sh_offset + sh_size > len(data) or str_off + str_size > len(data):
            raise ValueError("ELF symbol/string section out of bounds")
        str_limit = str_off + str_size
        ext_shndx = shndx_tables.get(sec_i)
        nsyms = sh_size // sh_entsize
        for sym_idx in range(nsyms):
            sym_off = sh_offset + sym_idx * sh_entsize
            st_name, st_info, _, st_shndx = struct.unpack_from(f"{end}IBBH", data, sym_off)
            if (st_info >> 4) not in (1, 2) or (st_info & 0x0F) != 2:  # STB_GLOBAL/WEAK + STT_FUNC
                continue
            if st_shndx == 0xFFFF:  # SHN_XINDEX
                if ext_shndx is None or (sym_idx + 1) * 4 > ext_shndx[1]:
                    raise ValueError("ELF SHN_XINDEX missing SHT_SYMTAB_SHNDX entry")
                (sec_idx,) = struct.unpack_from(f"{end}I", data, ext_shndx[0] + sym_idx * 4)
            elif st_shndx == 0 or st_shndx >= 0xFF00:
                continue
            else:
                sec_idx = st_shndx
            if 0 < sec_idx < len(sections) and (sections[sec_idx][1] & 0x4) != 0:  # SHF_EXECINSTR
                name = _read_cstr(data, str_off + st_name, str_limit)
                if name:
                    exports.add(name)
    return e_machine, exports


def _parse_elf64_shared_info(data: bytes) -> tuple[int, set[str]]:
    """Returns `(e_machine, defined_dynamic_exports)` for a 64-bit ELF shared object."""
    return _parse_elf64_info(data, allowed_e_types=(3,), sym_section_type=11)


def _parse_elf64_soname(data: bytes) -> str | None:
    """Returns the `DT_SONAME` string of a 64-bit ELF shared object, or `None` if absent."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] not in (1, 2):
        raise ValueError("not a 64-bit ELF binary")
    end = "<" if data[5] == 1 else ">"
    (e_shoff,) = struct.unpack_from(f"{end}Q", data, 40)
    e_shentsize, e_shnum = struct.unpack_from(f"{end}HH", data, 58)
    if e_shoff == 0 or e_shentsize < 64:
        raise ValueError("ELF section table missing or truncated")
    if e_shnum == 0 and e_shoff + e_shentsize <= len(data):
        (e_shnum,) = struct.unpack_from(f"{end}Q", data, e_shoff + 32)
    if e_shnum == 0 or e_shoff + e_shnum * e_shentsize > len(data):
        raise ValueError("ELF section table missing or truncated")
    sections: list[tuple[int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        (sh_type,) = struct.unpack_from(f"{end}I", data, off + 4)
        sh_offset, sh_size, sh_link = struct.unpack_from(f"{end}QQI", data, off + 24)
        (sh_entsize,) = struct.unpack_from(f"{end}Q", data, off + 56)
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))
    for sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type != 6:  # SHT_DYNAMIC
            continue
        ent_sz = sh_entsize if sh_entsize >= 16 else 16
        if sh_link >= len(sections):
            continue
        _, str_off, str_size, _, _ = sections[sh_link]
        if sh_offset + sh_size > len(data) or str_off + str_size > len(data):
            raise ValueError("ELF SHT_DYNAMIC/dynstr section out of bounds")
        pos = sh_offset
        while pos + ent_sz <= sh_offset + sh_size:
            d_tag, d_val = struct.unpack_from(f"{end}qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 14:  # DT_SONAME
                return _read_cstr(data, str_off + d_val, str_off + str_size)
            pos += ent_sz
    return None


def verify_xla_cdylib(
    lib_path: Path,
    arch: str,
    *,
    required_symbols: frozenset[str],
    lib_bytes: bytes | None = None,
) -> bytes:
    """Validates a Linux `librime_xla.so` cdylib: ELF64 arch, unversioned `DT_SONAME=librime_xla.so`,
    and exact dynamic function export set equal to `required_symbols` (derived from `rime_xla.h`)."""
    data = lib_bytes if lib_bytes is not None else lib_path.read_bytes()
    if not data:
        raise ValueError(f"XLA cdylib is empty: {lib_path}")
    if arch not in _ELF_MACHINE_BY_ARCH:
        raise ValueError(f"unsupported Linux arch for librime_xla.so: {arch!r}")
    e_machine, exports = _parse_elf64_shared_info(data)
    if e_machine != _ELF_MACHINE_BY_ARCH[arch]:
        raise ValueError(f"{lib_path} ELF machine {e_machine} disagrees with arch {arch!r}")
    soname = _parse_elf64_soname(data)
    if soname != "librime_xla.so":
        raise ValueError(f"{lib_path} DT_SONAME is {soname!r}, expected 'librime_xla.so'")
    if exports != required_symbols:
        missing = sorted(required_symbols - exports)
        extra = sorted(exports - required_symbols)
        raise ValueError(
            f"{lib_path} dynamic export set mismatch: missing={missing} extra={extra}"
        )
    return data


def _parse_macho_slice(
    sl: bytes, *, allowed_filetypes: tuple[int, ...] = (6, 8)
) -> tuple[int, tuple[int, int] | None, set[str]]:
    if len(sl) < 32:
        raise ValueError("Mach-O slice truncated")
    m4 = sl[:4]
    if m4 == b"\xcf\xfa\xed\xfe":
        end = "<"
    elif m4 == b"\xfe\xed\xfa\xcf":
        end = ">"
    else:
        raise ValueError(f"unsupported Mach-O magic: {m4!r}")
    cputype, _, filetype, ncmds, sizeofcmds, _, _ = struct.unpack_from(f"{end}IIIIIII", sl, 4)
    if filetype not in allowed_filetypes:
        raise ValueError(
            f"unexpected Mach-O filetype {filetype} (expected one of {allowed_filetypes})"
        )
    cmd_end = 32 + sizeofcmds
    if cmd_end > len(sl):
        raise ValueError("Mach-O load commands exceed slice size")

    minos: tuple[int, int] | None = None
    code_sects: set[int] = set()
    symtabs: list[tuple[int, int, int, int]] = []
    sect_index = 0
    off = 32
    for _ in range(ncmds):
        if off + 8 > cmd_end:
            raise ValueError("Mach-O load command truncated")
        cmd, cmdsize = struct.unpack_from(f"{end}II", sl, off)
        if cmdsize < 8 or off + cmdsize > cmd_end:
            raise ValueError("Mach-O load command size invalid")
        if cmd == 0x19:  # LC_SEGMENT_64
            if cmdsize < 72:
                raise ValueError("Mach-O LC_SEGMENT_64 truncated")
            (nsects,) = struct.unpack_from(f"{end}I", sl, off + 64)
            if 72 + nsects * 80 > cmdsize:
                raise ValueError("Mach-O LC_SEGMENT_64 sections exceed command size")
            for j in range(nsects):
                sect_index += 1
                (sec_flags,) = struct.unpack_from(f"{end}I", sl, off + 72 + j * 80 + 64)
                if (sec_flags & (0x80000000 | 0x00000400)) != 0:  # PURE/SOME_INSTRUCTIONS
                    code_sects.add(sect_index)
        elif cmd == 0x32 and cmdsize >= 16:  # LC_BUILD_VERSION
            _, raw_ver = struct.unpack_from(f"{end}II", sl, off + 8)
            ver = ((raw_ver >> 16) & 0xFFFF, (raw_ver >> 8) & 0xFF)
            minos = ver if minos is None else max(minos, ver)
        elif cmd == 0x24 and cmdsize >= 12:  # LC_VERSION_MIN_MACOSX
            (raw_ver,) = struct.unpack_from(f"{end}I", sl, off + 8)
            ver = ((raw_ver >> 16) & 0xFFFF, (raw_ver >> 8) & 0xFF)
            minos = ver if minos is None else max(minos, ver)
        elif cmd == 0x2 and cmdsize >= 24:  # LC_SYMTAB
            symoff, nsyms, stroff, strsize = struct.unpack_from(f"{end}IIII", sl, off + 8)
            if symoff + nsyms * 16 > len(sl) or stroff + strsize > len(sl):
                raise ValueError("Mach-O symbol table out of bounds")
            symtabs.append((symoff, nsyms, stroff, strsize))
        off += cmdsize

    exports: set[str] = set()
    for symoff, nsyms, stroff, strsize in symtabs:
        str_limit = stroff + strsize
        for idx in range(nsyms):
            n_strx, n_type, n_sect, _, _ = struct.unpack_from(f"{end}IBBHQ", sl, symoff + idx * 16)
            if (
                (n_type & 0xE0) == 0
                and (n_type & 0x0E) == 0x0E
                and (n_type & 0x01) == 0x01
                and n_sect in code_sects
            ):
                name = _read_cstr(sl, stroff + n_strx, str_limit)
                if name:
                    exports.add(name)
    return cputype, minos, exports


def _parse_macho_info(data: bytes) -> dict[int, tuple[tuple[int, int] | None, set[str]]]:
    if len(data) < 32:
        raise ValueError("Mach-O binary truncated")
    magic = data[:4]
    slices: list[bytes] = []
    if magic in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"):
        end = ">" if magic == b"\xca\xfe\xba\xbe" else "<"
        (nfat,) = struct.unpack_from(f"{end}I", data, 4)
        if 8 + nfat * 20 > len(data):
            raise ValueError("Mach-O fat header truncated")
        for i in range(nfat):
            _, _, offset, size, _ = struct.unpack_from(f"{end}IIIII", data, 8 + i * 20)
            if offset + size > len(data):
                raise ValueError("Mach-O fat slice out of bounds")
            slices.append(data[offset : offset + size])
    else:
        slices.append(data)
    out: dict[int, tuple[tuple[int, int] | None, set[str]]] = {}
    for sl in slices:
        cpu, minos, exports = _parse_macho_slice(sl)
        out[cpu] = (minos, exports)
    return out


def _parse_pe_dll_info(data: bytes) -> tuple[int, set[str]]:
    """Returns `(machine, exported_names)` for a 64-bit Windows PE32+ DLL / `.pyd`."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a Windows PE binary")
    (pe_off,) = struct.unpack_from("<I", data, 0x3C)
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\0\0":
        raise ValueError("missing PE signature")
    machine, num_sections, _, _, _, opt_size, chars = struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    if (chars & 0x2000) == 0:  # IMAGE_FILE_DLL
        raise ValueError("PE binary is not a DLL/extension (missing IMAGE_FILE_DLL)")
    opt_off = pe_off + 24
    if opt_size < 120 or opt_off + opt_size > len(data):
        raise ValueError("PE optional header missing or truncated")
    (opt_magic,) = struct.unpack_from("<H", data, opt_off)
    if opt_magic != 0x20B:  # PE32+
        raise ValueError(f"expected PE32+ (64-bit) optional header, got {opt_magic:#x}")
    (num_dirs,) = struct.unpack_from("<I", data, opt_off + 108)
    if num_dirs < 1:
        return machine, set()
    exp_rva, exp_size = struct.unpack_from("<II", data, opt_off + 112)
    if exp_rva == 0 or exp_size < 40:
        return machine, set()

    sec_off = opt_off + opt_size
    if sec_off + num_sections * 40 > len(data):
        raise ValueError("PE section table truncated")
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, sec_off + i * 40 + 8)
        sections.append((vaddr, max(vsize, raw_size), raw_ptr, raw_size))

    def rva_to_off(rva: int) -> int:
        for vaddr, span, raw_ptr, raw_size in sections:
            if vaddr <= rva < vaddr + span:
                delta = rva - vaddr
                if delta < raw_size and raw_ptr + delta < len(data):
                    return raw_ptr + delta
        raise ValueError(f"PE RVA {rva:#x} unmapped")

    exp_off = rva_to_off(exp_rva)
    if exp_off + 40 > len(data):
        raise ValueError("PE export directory truncated")
    (num_names,) = struct.unpack_from("<I", data, exp_off + 24)
    (names_rva,) = struct.unpack_from("<I", data, exp_off + 32)
    if num_names == 0:
        return machine, set()
    names_off = rva_to_off(names_rva)
    if names_off + num_names * 4 > len(data):
        raise ValueError("PE export name table truncated")
    exports: set[str] = set()
    for i in range(num_names):
        (name_rva,) = struct.unpack_from("<I", data, names_off + i * 4)
        name_off = rva_to_off(name_rva)
        exports.add(_read_cstr(data, name_off, len(data)))
    return machine, exports


def default_platform_tag(
    *, ext_path: Path | None = None, ext_bytes: bytes | None = None, glibc: str | None = None
) -> str:
    arch = _canonical_arch()
    if sys.platform == "linux":
        if glibc:
            maj, minor = _parse_glibc(glibc)
            return f"manylinux_{maj}_{minor}_{arch}"
        return f"linux_{arch}"
    if sys.platform == "darwin":
        mac_arch = "arm64" if arch == "aarch64" else arch
        ver: tuple[int, int] | None = None
        raw_ext = ext_bytes if ext_bytes is not None else (
            ext_path.read_bytes() if ext_path is not None and ext_path.is_file() else None
        )
        if raw_ext is not None:
            slices = _parse_macho_info(raw_ext)
            expected_cpu = _MACHO_CPUTYPE_BY_ARCH[mac_arch]
            if expected_cpu in slices:
                ver = slices[expected_cpu][0]
        if ver is None:
            env_ver = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip()
            raw_ver = env_ver or platform.mac_ver()[0]
            nums = [int(p) for p in raw_ver.split(".")[:2] if p.isdigit()]
            if len(nums) >= 2:
                ver = (nums[0], nums[1])
            elif len(nums) == 1:
                ver = (nums[0], 0)
        if ver is None:
            raise ValueError("cannot derive macOS deployment target; pass --platform-tag explicitly")
        # Per packaging.tags.mac_platforms, macOS >= 11 wheel tags use minor 0 exclusively.
        # Round non-zero minors up to (major + 1, 0) so we never emit an uninstallable tag or
        # understate the binary's deployment floor.
        maj, minor = ver
        if maj >= 11 and minor > 0:
            maj, minor = maj + 1, 0
        return f"macosx_{maj}_{minor}_{mac_arch}"
    if sys.platform == "win32":
        if arch == "x86_64":
            return "win_amd64"
        if arch == "aarch64":
            return "win_arm64"
        return f"win_{arch}"
    return f"{sys.platform}_{arch}"


def verify_extension_binary(
    ext_path: Path, plat_tag: str, *, glibc: str | None = None, ext_bytes: bytes | None = None
) -> bytes:
    """Validates binary format, CPU arch, `PyInit__rime` export, and OS compatibility floor;
    returns the verified byte snapshot so packaging never re-reads the file."""
    data = ext_bytes if ext_bytes is not None else ext_path.read_bytes()
    if not data:
        raise ValueError(f"extension binary is empty: {ext_path}")
    if glibc is not None:
        ml_claim = _parse_manylinux_tag(plat_tag)
        if ml_claim is None or _parse_glibc(glibc) != ml_claim[0]:
            raise ValueError(
                f"--glibc {glibc!r} requires a matching manylinux_* platform tag, got {plat_tag!r}"
            )
    if plat_tag.startswith(("linux_", "manylinux_")):
        ml = _parse_manylinux_tag(plat_tag)
        m_lx = re.fullmatch(r"linux_(x86_64|aarch64)", plat_tag)
        if ml is not None:
            _, tag_arch = ml
        elif m_lx is not None:
            tag_arch = m_lx.group(1)
        else:
            raise ValueError(f"unsupported Linux platform tag: {plat_tag!r}")
        e_machine, exports = _parse_elf64_shared_info(data)
        if e_machine != _ELF_MACHINE_BY_ARCH[tag_arch]:
            raise ValueError(f"{ext_path} ELF machine {e_machine} disagrees with {plat_tag!r}")
        if "PyInit__rime" not in exports:
            raise ValueError(f"{ext_path} does not export dynamic symbol PyInit__rime")
        return data
    if plat_tag.startswith("macosx_"):
        m_mac = re.fullmatch(r"macosx_([0-9]+)_([0-9]+)_(x86_64|arm64)", plat_tag)
        if m_mac is None:
            raise ValueError(f"unsupported macOS platform tag: {plat_tag!r}")
        claim_ver = (int(m_mac.group(1)), int(m_mac.group(2)))
        if claim_ver[0] >= 11 and claim_ver[1] != 0:
            raise ValueError(
                f"macOS >= 11 wheel tags must use minor 0 per packaging.tags.mac_platforms; got {plat_tag!r}"
            )
        slices = _parse_macho_info(data)
        expected_cpu = _MACHO_CPUTYPE_BY_ARCH[m_mac.group(3)]
        if expected_cpu not in slices:
            raise ValueError(f"{ext_path} Mach-O arch {sorted(slices)} disagrees with {plat_tag!r}")
        minos, exports = slices[expected_cpu]
        if minos is not None and minos > claim_ver:
            raise ValueError(
                f"{ext_path} requires macOS {minos[0]}.{minos[1]}, exceeding claimed {plat_tag!r}"
            )
        if "_PyInit__rime" not in exports and "PyInit__rime" not in exports:
            raise ValueError(f"{ext_path} Mach-O slice does not export _PyInit__rime")
        return data
    if plat_tag.startswith("win_"):
        m_win = re.fullmatch(r"win_(amd64|arm64)", plat_tag)
        if m_win is None:
            raise ValueError(f"unsupported Windows platform tag: {plat_tag!r}")
        machine, exports = _parse_pe_dll_info(data)
        if machine != _PE_MACHINE_BY_ARCH[m_win.group(1)]:
            raise ValueError(f"{ext_path} PE machine {machine:#x} disagrees with {plat_tag!r}")
        if "PyInit__rime" not in exports:
            raise ValueError(f"{ext_path} PE DLL does not export PyInit__rime")
        return data
    raise ValueError(f"unsupported platform tag: {plat_tag!r}")


def _auditwheel_overall_tag(staged_wheel: Path) -> tuple[str, str]:
    """Queries `auditwheel` via its public `show --json` CLI (`auditwheel` on PATH or
    `sys.executable -m auditwheel`) for the wheel's architecture-specific manylinux compatibility
    tag; fails closed if `auditwheel` is unavailable."""
    aw_bin = shutil.which("auditwheel")
    if aw_bin is not None:
        cmd = [aw_bin, "show", "--json", str(staged_wheel)]
    elif importlib.util.find_spec("auditwheel") is not None:
        cmd = [sys.executable, "-m", "auditwheel", "show", "--json", str(staged_wheel)]
    else:
        raise RuntimeError(
            "verifying manylinux_* compatibility requires auditwheel==6.8.2 "
            "(install auditwheel or match tools/ci/package.sh)"
        )
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"auditwheel show --json failed (exit {proc.returncode}): {proc.stderr}")
    payload = json.loads(proc.stdout)
    return str(payload["overall_tag"]), str(payload.get("sym_tag", ""))


def verify_manylinux_wheel(staged_wheel: Path, plat_tag: str) -> None:
    parsed = _parse_manylinux_tag(plat_tag)
    if parsed is None:
        return
    claim_ver, tag_arch = parsed
    overall_tag, sym_tag = _auditwheel_overall_tag(staged_wheel)
    actual = _parse_manylinux_tag(overall_tag)
    if actual is None:
        raise ValueError(
            f"auditwheel rejected {plat_tag}: overall_tag={overall_tag!r} (sym_tag={sym_tag!r})"
        )
    actual_ver, actual_arch = actual
    if actual_arch != tag_arch or actual_ver > claim_ver:
        raise ValueError(
            f"auditwheel reports {overall_tag!r} (sym_tag={sym_tag!r}), "
            f"which does not satisfy claimed {plat_tag!r}"
        )


def _find_apache_license(repo_root: Path) -> bytes:
    for rel in ("rust/LICENSE", "LICENSE"):
        candidate = repo_root / rel
        if candidate.is_file():
            raw = candidate.read_bytes()
            text = raw.decode("utf-8", errors="replace")
            if "Apache License" in text and "Version 2.0" in text:
                return raw
    raise FileNotFoundError(
        f"Apache-2.0 LICENSE not found in {repo_root / 'rust' / 'LICENSE'} or {repo_root / 'LICENSE'}"
    )


def _find_highs_license(repo_root: Path) -> bytes:
    path = repo_root / "licenses" / "highs-LICENSE"
    if not path.is_file():
        raise FileNotFoundError(f"required HiGHS license notice missing: {path}")
    return path.read_bytes()


def _render_package_init_pyi(stub_text: str) -> bytes:
    """Generates package-relative `rime/__init__.pyi` re-exporting every runtime symbol from
    `._rime` while keeping type-only declarations (`TypedDict`, `Protocol`, type aliases) in
    private `rime/_rime.pyi`."""
    names = runtime_names(stub_text)
    lines = [
        '"""Public type stubs for the standalone `rime` package."""',
        "",
        "from ._rime import (",
        *[f"    {name} as {name}," for name in sorted(names)],
        ")",
        "",
        "__version__: str",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _extract_cargo_artifact(json_stdout: str, *, target_name: str, crate_type: str) -> Path:
    found: list[Path] = []
    for line in json_stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        target = msg.get("target", {})
        if target.get("name") != target_name or crate_type not in target.get("crate_types", ()):
            continue
        for fname in msg.get("filenames", ()):
            p = Path(fname)
            if crate_type == "staticlib" and p.suffix in (".a", ".lib"):
                found.append(p)
            elif crate_type == "cdylib" and p.suffix in (".so", ".dylib", ".dll", ".pyd"):
                found.append(p)
    if len(found) != 1:
        raise RuntimeError(f"expected 1 Cargo {crate_type} artifact for {target_name}, found {found}")
    return found[0]


def build_extension_binary(repo_root: Path, work_dir: Path, *, glibc: str | None = None) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    build_script = repo_root / "tools" / "build_rust.sh"
    if sys.platform == "linux" and build_script.is_file():
        env = {**os.environ, "DEW_RUST_DESTINATION": str(work_dir)}
        if glibc:
            _parse_glibc(glibc)
            env["DEW_RUST_GLIBC"] = glibc
        subprocess.run(["sh", str(build_script)], cwd=repo_root, env=env, check=True)
        built = work_dir / "_rime.abi3.so"
    else:
        target_parent = None if sys.platform == "win32" else work_dir
        with tempfile.TemporaryDirectory(prefix="rt_", dir=target_parent) as short_target_dir:
            cargo_sub = "rustc"
            extra_target: list[str] = []
            if sys.platform == "linux" and glibc:
                maj, minor = _parse_glibc(glibc)
                if shutil.which("cargo-zigbuild") is None:
                    raise RuntimeError(
                        "--glibc on standalone Linux builds requires tools/build_rust.sh or cargo-zigbuild"
                    )
                cargo_sub = "zigbuild"
                extra_target = ["--target", f"{_canonical_arch()}-unknown-linux-gnu.{maj}.{minor}"]
            cmd = [
                "cargo",
                cargo_sub,
                "--release",
                "--locked",
                "--lib",
                "--manifest-path",
                "rust/Cargo.toml",
                "-p",
                "rime-py",
                "--message-format=json-render-diagnostics",
                *extra_target,
            ]
            if sys.platform == "darwin":
                cmd.extend(["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"])
            toolchain = repo_root / "tools" / "rust_toolchain.sh"
            full_cmd = (
                ["sh", str(toolchain), *cmd] if sys.platform == "linux" and toolchain.is_file() else cmd
            )
            env = {**os.environ}
            if sys.platform == "linux" and not env.get("CARGO_TARGET_DIR"):
                rust_home = Path(env.get("DEW_RUST_HOME") or (Path.home() / ".cache" / "dew" / "rust"))
                env["CARGO_TARGET_DIR"] = str(rust_home / "target")
            env.setdefault("CARGO_TARGET_DIR", short_target_dir)
            env.setdefault("PYO3_PYTHON", sys.executable)
            proc = subprocess.run(full_cmd, cwd=repo_root, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"cargo {cargo_sub} -p rime-py failed (exit {proc.returncode}):\n"
                    f"{proc.stderr.strip()}"
                )
            built_artifact = _extract_cargo_artifact(
                proc.stdout, target_name="_rime", crate_type="cdylib"
            )
            built = work_dir / built_artifact.name
            shutil.copyfile(built_artifact, built)
    if not built.is_file() or built.stat().st_size == 0:
        raise FileNotFoundError(f"built extension missing or empty at {built}")
    return built


def build_xla_cdylib(
    repo_root: Path,
    work_dir: Path,
    *,
    glibc: str | None = None,
    target_triple: str | None = None,
    target_dir: Path | None = None,
) -> Path:
    """Builds Linux `librime_xla.so` (`cdylib`) with the exact same glibc floor as `_rime.abi3.so`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    triple = target_triple or default_target_triple()
    if "linux" not in triple:
        raise ValueError(f"librime_xla.so cdylib is Linux-only, got {triple!r}")
    if not _TRIPLE_RE.fullmatch(triple):
        raise ValueError(f"invalid Rust target triple: {triple!r}")
    build_script = repo_root / "tools" / "build_rust.sh"
    if (
        sys.platform == "linux"
        and target_dir is None
        and triple == default_target_triple()
        and build_script.is_file()
    ):
        # Route through `tools/build_rust.sh` so `rime-xla` builds from the exact same synced
        # `$DEW_RUST_HOME/src` and `$DEW_RUST_HOME/target` as `rime-py`, reusing all 14 shared
        # workspace crates and prebuilt HiGHS instead of cold-compiling a second time.
        env = {
            **os.environ,
            "DEW_RUST_CRATE": "rime-xla",
            "DEW_RUST_DESTINATION": str(work_dir),
        }
        if glibc:
            _parse_glibc(glibc)
            env["DEW_RUST_GLIBC"] = glibc
        subprocess.run(["sh", str(build_script)], cwd=repo_root, env=env, check=True)
        built = work_dir / "librime_xla.so"
        if not built.is_file() or built.stat().st_size == 0:
            raise FileNotFoundError(f"built librime_xla.so missing or empty at {built}")
        return built
    with tempfile.TemporaryDirectory(prefix="rx_", dir=work_dir) as short_target_dir:
        cargo_sub = "build"
        if glibc:
            maj, minor = _parse_glibc(glibc)
            if shutil.which("cargo-zigbuild") is None:
                raise RuntimeError("--glibc for librime_xla.so requires cargo-zigbuild on PATH")
            cargo_sub = "zigbuild"
            cargo_target = f"{triple}.{maj}.{minor}"
        else:
            cargo_target = triple
        cmd = [
            "cargo",
            cargo_sub,
            "--release",
            "--locked",
            "--manifest-path",
            "rust/Cargo.toml",
            "-p",
            "rime-xla",
            "--target",
            cargo_target,
            "--message-format=json-render-diagnostics",
        ]
        toolchain = repo_root / "tools" / "rust_toolchain.sh"
        full_cmd = (
            ["sh", str(toolchain), *cmd] if sys.platform == "linux" and toolchain.is_file() else cmd
        )
        env = dict(os.environ)
        if target_dir is not None:
            env["CARGO_TARGET_DIR"] = str(target_dir)
        elif not env.get("CARGO_TARGET_DIR"):
            # Share the node's Cargo target dir with `tools/build_rust.sh` so `rime-xla` reuses
            # compiled `libhighs.a` and all 14 shared workspace crates instead of cold-building twice.
            rust_home = Path(env.get("DEW_RUST_HOME") or (Path.home() / ".cache" / "dew" / "rust"))
            env["CARGO_TARGET_DIR"] = str(rust_home / "target")
        env.setdefault("CARGO_TARGET_DIR", short_target_dir)
        proc = subprocess.run(full_cmd, cwd=repo_root, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"cargo {cargo_sub} -p rime-xla --target {cargo_target} failed "
                f"(exit {proc.returncode}):\n{proc.stderr.strip()}"
            )
        built_artifact = _extract_cargo_artifact(
            proc.stdout, target_name="rime_xla", crate_type="cdylib"
        )
        built = work_dir / "librime_xla.so"
        shutil.copyfile(built_artifact, built)
    if not built.is_file() or built.stat().st_size == 0:
        raise FileNotFoundError(f"built librime_xla.so missing or empty at {built}")
    return built


def _render_metadata(version: str, readme_text: str) -> str:
    return "\n".join(
        [
            "Metadata-Version: 2.4",
            "Name: rime",
            f"Version: {version}",
            "Summary: Formally verified GPU compiler core (compiled abi3-py312 extension)",
            "Home-page: https://rime.dewml.dev",
            "Author-email: Ashish Kumar Singh <ashishkmr472@gmail.com>",
            "License-Expression: Apache-2.0 AND MIT",
            "License-File: LICENSE",
            "License-File: highs-LICENSE",
            "Project-URL: Source, https://github.com/AshishKumar4/rime",
            "Project-URL: Documentation, https://rime.dewml.dev",
            "Requires-Python: >=3.12",
            "Description-Content-Type: text/markdown",
            "",
            readme_text.strip(),
            "",
        ]
    )


def _render_wheel_info(platform_tag: str) -> str:
    return "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: rime-packaging",
            "Root-Is-Purelib: false",
            f"Tag: {_PYTHON_ABI_TAG}-{platform_tag}",
            "",
        ]
    )


def _record_entry(arcname: str, payload: bytes) -> str:
    digest = hashlib.sha256(payload).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(payload)}"


def _add_deterministic_bytes(
    zf: zipfile.ZipFile, arcname: str, payload: bytes, *, executable: bool = False
) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=_FIXED_ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    mode = 0o755 if executable else 0o644
    info.external_attr = (0o100000 | mode) << 16
    zf.writestr(info, payload)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def package_wheel(
    repo_root: Path,
    out_dir: Path,
    *,
    prebuilt_ext: Path | None = None,
    prebuilt_xla_lib: Path | None = None,
    platform_tag: str | None = None,
    glibc: str | None = None,
    version_override: str | None = None,
) -> WheelOutputs:
    raw_version = version_override if version_override is not None else workspace_version(repo_root)
    version = normalize_wheel_version(raw_version)
    out_dir.mkdir(parents=True, exist_ok=True)

    xla_lib_bytes: bytes | None = None
    with tempfile.TemporaryDirectory(prefix=".rime_ext_build_", dir=out_dir) as build_dir:
        build_path = Path(build_dir)
        ext_src = (
            prebuilt_ext
            if prebuilt_ext is not None
            else build_extension_binary(repo_root, build_path, glibc=glibc)
        )
        raw_ext = ext_src.read_bytes()
        plat_tag = platform_tag or default_platform_tag(ext_bytes=raw_ext, glibc=glibc)
        if not _PLAT_TAG_RE.fullmatch(plat_tag):
            raise ValueError(f"invalid platform tag: {plat_tag!r}")
        ext_bytes = verify_extension_binary(ext_src, plat_tag, glibc=glibc, ext_bytes=raw_ext)

        is_linux_wheel = plat_tag.startswith(("linux_", "manylinux_"))
        if is_linux_wheel:
            ml = _parse_manylinux_tag(plat_tag)
            arch = ml[1] if ml is not None else plat_tag.split("_", 1)[1]
            if prebuilt_xla_lib is not None:
                xla_src = prebuilt_xla_lib
            elif prebuilt_ext is not None:
                raise ValueError(
                    "Linux wheel packaging with --prebuilt-ext requires --prebuilt-xla-lib "
                    "(librime_xla.so must always be bundled in Linux wheels)"
                )
            else:
                xla_src = build_xla_cdylib(
                    repo_root,
                    build_path / "xla",
                    glibc=glibc,
                    target_triple=f"{arch}-unknown-linux-gnu",
                )
            xla_lib_bytes = verify_xla_cdylib(
                xla_src, arch, required_symbols=required_c_abi_symbols(repo_root)
            )

    pkg_dir = repo_root / "rust" / "packaging" / "rime"
    init_text = (pkg_dir / "__init__.py").read_text(encoding="utf-8")
    init_text, replaced = re.subn(
        r"^__version__: str = .*$",
        f"__version__: str = {version!r}",
        init_text,
        count=1,
        flags=re.MULTILINE,
    )
    if replaced != 1:
        raise ValueError(f"could not normalize __version__ in {pkg_dir / '__init__.py'}")

    arch_doc = repo_root / "rust" / "docs" / "architecture.md"
    readme_text = (
        arch_doc.read_text(encoding="utf-8")
        if arch_doc.is_file()
        else "Rime: formally verified GPU compiler core."
    )
    dist_info = f"rime-{version}.dist-info"
    metadata_bytes = _render_metadata(version, readme_text).encode("utf-8")
    wheel_info_bytes = _render_wheel_info(plat_tag).encode("utf-8")

    # Package-private extension ownership under `rime/` avoids any file collision with `dewml`.
    entries: list[tuple[str, bytes, bool]] = [
        (f"rime/{extension_filename_for_platform(plat_tag)}", ext_bytes, True),
        ("rime/__init__.py", init_text.encode("utf-8"), False),
        ("rime/py.typed", (pkg_dir / "py.typed").read_bytes(), False),
        # What sources each exported name, and librime_xla.so, rests on.
        (
            "rime/parts.json",
            table_bytes(repo_root, library=xla_lib_bytes, prebuilt_library=prebuilt_xla_lib is not None, extension=raw_ext if prebuilt_ext else None),
            False,
        ),
        (f"{dist_info}/METADATA", metadata_bytes, False),
        (f"{dist_info}/WHEEL", wheel_info_bytes, False),
        (f"{dist_info}/licenses/LICENSE", _find_apache_license(repo_root), False),
        (f"{dist_info}/licenses/highs-LICENSE", _find_highs_license(repo_root), False),
    ]
    if xla_lib_bytes is not None:
        entries.append(("rime/librime_xla.so", xla_lib_bytes, True))
    stub_path = repo_root / "src" / "_rime.pyi"
    if stub_path.is_file():
        stub_text = stub_path.read_text(encoding="utf-8")
        entries.append(("rime/_rime.pyi", stub_text.encode("utf-8"), False))
        entries.append(("rime/__init__.pyi", _render_package_init_pyi(stub_text), False))

    entries.sort(key=lambda item: item[0])
    record_name = f"{dist_info}/RECORD"
    record_lines = [_record_entry(name, data) for name, data, _ in entries]
    record_lines.append(f"{record_name},,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

    wheel_name = f"rime-{version}-{_PYTHON_ABI_TAG}-{plat_tag}.whl"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data, is_exec in entries:
            _add_deterministic_bytes(zf, name, data, executable=is_exec)
        _add_deterministic_bytes(zf, record_name, record_bytes, executable=False)
    wheel_bytes = buf.getvalue()

    # Stage wheel inside a private directory with its real PEP 427 filename so `auditwheel`
    # inspects it BEFORE atomically publishing final outputs or sidecars.
    with tempfile.TemporaryDirectory(prefix=".rime_whl_stage_", dir=out_dir) as stage_dir:
        staged_whl = Path(stage_dir) / wheel_name
        staged_whl.write_bytes(wheel_bytes)
        if _parse_manylinux_tag(plat_tag) is not None or glibc is not None:
            verify_manylinux_wheel(staged_whl, plat_tag)

    wheel_path = out_dir / wheel_name
    wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()
    metadata_path = out_dir / f"{wheel_name}.metadata"
    sha256_path = out_dir / f"{wheel_name}.sha256"
    _atomic_write_bytes(wheel_path, wheel_bytes)
    _atomic_write_bytes(metadata_path, metadata_bytes)
    _atomic_write_bytes(sha256_path, f"{wheel_sha}  {wheel_name}\n".encode("utf-8"))
    return WheelOutputs(
        wheel_path=wheel_path,
        metadata_path=metadata_path,
        sha256_path=sha256_path,
        sha256_hex=wheel_sha,
    )


def build_staticlib(
    repo_root: Path, target_triple: str, target_dir: Path | None = None
) -> Path:
    if not _TRIPLE_RE.fullmatch(target_triple):
        raise ValueError(f"invalid Rust target triple: {target_triple!r}")
    toolchain = repo_root / "tools" / "rust_toolchain.sh"
    cargo_args = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        "rust/Cargo.toml",
        "-p",
        "rime-xla",
        "--target",
        target_triple,
        "--message-format=json-render-diagnostics",
    ]
    cmd = (
        ["sh", str(toolchain), *cargo_args]
        if sys.platform == "linux" and toolchain.is_file()
        else cargo_args
    )
    env = dict(os.environ)
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(target_dir)
    proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo build -p rime-xla --target {target_triple} failed (exit {proc.returncode}):\n"
            f"{proc.stderr.strip()}"
        )
    built = _extract_cargo_artifact(proc.stdout, target_name="rime_xla", crate_type="staticlib")
    if not built.is_file() or built.stat().st_size == 0:
        raise FileNotFoundError(f"built staticlib missing or empty at {built}")
    return built


def verify_staticlib_archive(
    staticlib: Path, target_triple: str, *, required_symbols: frozenset[str]
) -> bytes:
    """Inspects every ELF64/Mach-O object member inside a Unix `.a` archive in pure Python,
    verifying target architecture and exported `rime_xla` C ABI function symbols without host `nm`;
    returns the verified byte snapshot so packaging never re-reads the file."""
    data = staticlib.read_bytes()
    if not data.startswith(b"!<arch>\n"):
        raise ValueError(f"{staticlib} is not a Unix ar static archive")
    arch = target_triple.split("-", 1)[0]
    expect_darwin = "apple-darwin" in target_triple
    expect_linux = "linux" in target_triple
    if not (expect_linux or expect_darwin):
        raise ValueError(f"unsupported staticlib target triple: {target_triple!r}")
    if expect_linux and arch not in _ELF_MACHINE_BY_ARCH:
        raise ValueError(f"unsupported Linux staticlib arch in triple {target_triple!r}")
    if expect_darwin and arch not in _MACHO_CPUTYPE_BY_ARCH:
        raise ValueError(f"unsupported macOS staticlib arch in triple {target_triple!r}")

    pos = 8
    obj_count = 0
    found: set[str] = set()
    while pos + 60 <= len(data):
        hdr = data[pos : pos + 60]
        if hdr[58:60] != b"`\n":
            raise ValueError(f"{staticlib} has malformed ar member header at offset {pos}")
        name_field = hdr[:16].decode("ascii", errors="replace").strip()
        size = int(hdr[48:58].decode("ascii").strip())
        body_start = pos + 60
        body_end = body_start + size
        if body_end > len(data):
            raise ValueError(f"{staticlib} truncated ar member at offset {pos}")
        payload = data[body_start:body_end]
        if name_field.startswith("#1/"):
            ext_len = int(name_field[3:])
            if ext_len < 0 or ext_len > len(payload):
                raise ValueError(f"{staticlib} truncated BSD extended member name at offset {pos}")
            payload = payload[ext_len:]
        if payload.startswith(b"\x7fELF"):
            if not expect_linux:
                raise ValueError(
                    f"{staticlib} contains ELF object for non-Linux triple {target_triple!r}"
                )
            e_machine, syms = _parse_elf64_info(
                payload, allowed_e_types=(1,), sym_section_type=2
            )
            if e_machine != _ELF_MACHINE_BY_ARCH[arch]:
                raise ValueError(
                    f"{staticlib} ELF member machine {e_machine} disagrees with {target_triple!r}"
                )
            found.update(s for s in syms if s in required_symbols)
            obj_count += 1
        elif len(payload) >= 8 and payload[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
            if not expect_darwin:
                raise ValueError(
                    f"{staticlib} contains Mach-O object for non-macOS triple {target_triple!r}"
                )
            cputype, _, syms = _parse_macho_slice(payload, allowed_filetypes=(1,))
            if cputype != _MACHO_CPUTYPE_BY_ARCH[arch]:
                raise ValueError(
                    f"{staticlib} Mach-O member cputype {cputype:#x} disagrees with {target_triple!r}"
                )
            for s in syms:
                normalized = s[1:] if s.startswith("_") else s
                if normalized in required_symbols:
                    found.add(normalized)
            obj_count += 1
        pos = body_end + (body_end & 1)
    if obj_count == 0:
        raise ValueError(f"{staticlib} contains zero recognized ELF/Mach-O object members")
    missing = sorted(required_symbols - found)
    if missing:
        raise RuntimeError(f"{staticlib} missing required C ABI symbol(s): {', '.join(missing)}")
    return data


def smoke_link_archive(archive_path: Path, scratch_root: Path) -> str:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise RuntimeError("C++17 compiler not found for --smoke-link")
    with tempfile.TemporaryDirectory(prefix="rime_xla_smoke_", dir=scratch_root) as tmp_str:
        tmp = Path(tmp_str)
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(tmp, filter="data")
        roots = [p for p in tmp.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise RuntimeError(f"expected one top-level directory in {archive_path}, got {roots}")
        pkg = roots[0]
        src_cpp = tmp / "smoke.cpp"
        bin_path = tmp / "smoke"
        src_cpp.write_text(_SMOKE_CPP, encoding="utf-8")
        link_libs = ["-lpthread", "-ldl", "-lm"] if sys.platform == "linux" else []
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-fno-exceptions",
                "-DRIME_XLA_STATIC_LINK",
                f"-I{pkg / 'include'}",
                str(src_cpp),
                str(pkg / "lib" / "librime_xla.a"),
                *link_libs,
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        out = run.stdout.strip()
        if not out.startswith("RIME_XLA_SMOKE_OK:"):
            raise RuntimeError(f"unexpected smoke binary output: {out!r}")

        cdylib_path = pkg / "lib" / "librime_xla.so"
        if sys.platform == "linux":
            if not cdylib_path.is_file():
                raise RuntimeError(f"missing required Linux dynamic library {cdylib_path}")
            dl_cpp = tmp / "smoke_dlopen.cpp"
            dl_bin = tmp / "smoke_dlopen"
            dl_cpp.write_text(_SMOKE_DLOPEN_CPP, encoding="utf-8")
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-fno-exceptions",
                    f"-I{pkg / 'include'}",
                    str(dl_cpp),
                    "-ldl",
                    "-o",
                    str(dl_bin),
                ],
                check=True,
            )
            dl_run = subprocess.run(
                [str(dl_bin), str(cdylib_path)], capture_output=True, text=True, check=True
            )
            dl_out = dl_run.stdout.strip()
            if not dl_out.startswith("RIME_XLA_DLOPEN_OK:"):
                raise RuntimeError(f"unexpected dlopen smoke binary output: {dl_out!r}")
        return out


def _write_deterministic_tar_gz(fd: int, files: list[tuple[str, bytes]]) -> None:
    with os.fdopen(fd, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for arcname, payload in files:
                    ti = tarfile.TarInfo(name=arcname)
                    ti.size = len(payload)
                    ti.mode = 0o644
                    ti.mtime = 0
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = ""
                    ti.gname = ""
                    tf.addfile(ti, io.BytesIO(payload))
        raw_f.flush()
        os.fsync(raw_f.fileno())


def package_rime_xla_archive(
    repo_root: Path,
    out_dir: Path,
    *,
    prebuilt_lib: Path | None = None,
    prebuilt_cdylib: Path | None = None,
    target_triple: str | None = None,
    version_override: str | None = None,
    target_dir: Path | None = None,
    smoke_link: bool = False,
) -> ArchiveOutputs:
    version = validate_bzlmod_version(
        version_override if version_override is not None else workspace_version(repo_root)
    )
    triple = target_triple or default_target_triple()
    if not _TRIPLE_RE.fullmatch(triple):
        raise ValueError(f"invalid Rust target triple: {triple!r}")
    if "windows" in triple:
        raise ValueError(
            f"Bzlmod @rime_xla archive currently targets Unix staticlibs (librime_xla.a), got {triple!r}"
        )
    if smoke_link and triple != default_target_triple():
        raise ValueError(
            f"--smoke-link requires host target triple {default_target_triple()!r}, got {triple!r}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    required = required_c_abi_symbols(repo_root)
    lib_src = (
        prebuilt_lib
        if prebuilt_lib is not None
        else build_staticlib(repo_root, triple, target_dir=target_dir)
    )
    lib_bytes = verify_staticlib_archive(lib_src, triple, required_symbols=required)

    cdylib_bytes: bytes | None = None
    if "linux" in triple:
        arch = triple.split("-", 1)[0]
        if prebuilt_cdylib is not None:
            cdylib_bytes = verify_xla_cdylib(prebuilt_cdylib, arch, required_symbols=required)
        elif prebuilt_lib is not None:
            raise ValueError(
                "Linux xla-archive packaging with --prebuilt-lib requires --prebuilt-xla-lib "
                "(librime_xla.so must always be bundled in Linux @rime_xla archives)"
            )
        else:
            with tempfile.TemporaryDirectory(prefix=".rime_xla_so_", dir=out_dir) as so_dir:
                so_src = build_xla_cdylib(
                    repo_root,
                    Path(so_dir),
                    target_triple=triple,
                    target_dir=target_dir,
                )
                cdylib_bytes = verify_xla_cdylib(so_src, arch, required_symbols=required)

    crate_dir = repo_root / "rust" / "crates" / "rime-xla"
    module_raw = (crate_dir / "bzlmod" / "MODULE.bazel").read_text(encoding="utf-8")
    module_text, replaced = re.subn(r'version = "[^"]+"', f'version = "{version}"', module_raw, count=1)
    if replaced != 1:
        raise ValueError(f"could not update module version in {crate_dir / 'bzlmod' / 'MODULE.bazel'}")

    prefix = f"rime_xla-{version}-{triple}"
    raw_files: list[tuple[str, bytes]] = [
        (f"{prefix}/BUILD.bazel", (crate_dir / "bzlmod" / "BUILD.bazel").read_bytes()),
        (f"{prefix}/LICENSE", _find_apache_license(repo_root)),
        (f"{prefix}/MODULE.bazel", module_text.encode("utf-8")),
        (f"{prefix}/include/rime_xla.h", (crate_dir / "include" / "rime_xla.h").read_bytes()),
        (
            f"{prefix}/include/rime_xla_wire.hpp",
            (crate_dir / "include" / "rime_xla_wire.hpp").read_bytes(),
        ),
        (f"{prefix}/lib/librime_xla.a", lib_bytes),
    ]
    if cdylib_bytes is not None:
        raw_files.append((f"{prefix}/lib/librime_xla.so", cdylib_bytes))
    files: list[tuple[str, bytes]] = sorted(raw_files, key=lambda item: item[0])

    archive_name = f"{prefix}.tar.gz"
    archive_path = out_dir / archive_name
    sha256_path = out_dir / f"{archive_name}.sha256"
    sri_path = out_dir / f"{archive_name}.sri"

    fd, staged_name = tempfile.mkstemp(dir=out_dir, prefix=f".{archive_name}.", suffix=".tmp")
    staged_path = Path(staged_name)
    try:
        _write_deterministic_tar_gz(fd, files)
        if smoke_link:
            smoke_link_archive(staged_path, out_dir)
        digest_bytes = hashlib.sha256(staged_path.read_bytes()).digest()
        sha256_hex = digest_bytes.hex()
        sri = "sha256-" + base64.b64encode(digest_bytes).decode("ascii")
        os.replace(staged_path, archive_path)
    except BaseException:
        staged_path.unlink(missing_ok=True)
        raise

    _atomic_write_bytes(sha256_path, f"{sha256_hex}  {archive_name}\n".encode("utf-8"))
    _atomic_write_bytes(sri_path, f"{sri}\n".encode("utf-8"))
    return ArchiveOutputs(
        archive_path=archive_path,
        sha256_path=sha256_path,
        sri_path=sri_path,
        sha256_hex=sha256_hex,
        sri_integrity=sri,
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build standalone Rime release artifacts.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wheel = sub.add_parser("wheel", help="Build standalone rime cp312-abi3 wheel.")
    p_wheel.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    p_wheel.add_argument("--out-dir", type=Path, required=True)
    p_wheel.add_argument("--prebuilt-ext", type=Path, default=None)
    p_wheel.add_argument("--prebuilt-xla-lib", type=Path, default=None)
    p_wheel.add_argument("--platform-tag", type=str, default=None)
    p_wheel.add_argument("--glibc", type=str, default=None)
    p_wheel.add_argument("--version", type=str, default=None)

    p_xla = sub.add_parser("xla-archive", help="Build Bzlmod @rime_xla archive (staticlib + Linux cdylib).")
    p_xla.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    p_xla.add_argument("--out-dir", type=Path, required=True)
    p_xla.add_argument("--prebuilt-lib", type=Path, default=None)
    p_xla.add_argument("--prebuilt-xla-lib", type=Path, default=None)
    p_xla.add_argument("--target-triple", type=str, default=None)
    p_xla.add_argument("--target-dir", type=Path, default=None)
    p_xla.add_argument("--version", type=str, default=None)
    p_xla.add_argument("--smoke-link", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "wheel":
        out_w = package_wheel(
            args.repo_root.resolve(),
            args.out_dir.resolve(),
            prebuilt_ext=args.prebuilt_ext.resolve() if args.prebuilt_ext else None,
            prebuilt_xla_lib=args.prebuilt_xla_lib.resolve() if args.prebuilt_xla_lib else None,
            platform_tag=args.platform_tag,
            glibc=args.glibc,
            version_override=args.version,
        )
        sys.stdout.write(f"wheel={out_w.wheel_path}\nsha256={out_w.sha256_hex}\n")
        return 0

    out_a = package_rime_xla_archive(
        args.repo_root.resolve(),
        args.out_dir.resolve(),
        prebuilt_lib=args.prebuilt_lib.resolve() if args.prebuilt_lib else None,
        prebuilt_cdylib=args.prebuilt_xla_lib.resolve() if args.prebuilt_xla_lib else None,
        target_triple=args.target_triple,
        target_dir=args.target_dir.resolve() if args.target_dir else None,
        version_override=args.version,
        smoke_link=args.smoke_link,
    )
    sys.stdout.write(
        f"archive={out_a.archive_path}\nsha256={out_a.sha256_hex}\nsri={out_a.sri_integrity}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
