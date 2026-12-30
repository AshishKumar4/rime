"""Deterministic release packager of the `rime` wheel, for Linux x86_64 and aarch64.

`wheel` builds the PEP 427 `cp312-abi3` wheel (`rime-<pep440>-cp312-abi3-<plat>.whl`) at
`[workspace.package].version` of `rust/Cargo.toml`: package-private `rime/_rime.abi3.so` (zero collision
with `dewml`'s top-level `_rime`) and `rime/librime_xla.so`, package-relative `rime/__init__.pyi` +
`rime/_rime.pyi`, Apache-2.0 + HiGHS MIT license notices with Metadata 2.4 `License-File` entries,
pure-Python ELF export & arch checks plus `auditwheel` policy verification for `manylinux_*` targets, exact
SHA-256 `RECORD`, and PEP 658 `.metadata` + `.sha256` sidecars for `pypi.dewml.dev`.
"""

from __future__ import annotations

import argparse
import ast
import base64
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
_GLIBC_VER_RE = re.compile(r"^([0-9]+)\.([0-9]+)$")
_MANYLINUX_LEGACY = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}

@dataclass(frozen=True, slots=True)
class WheelOutputs:
    wheel_path: Path
    metadata_path: Path
    sha256_path: Path
    sha256_hex: str


def normalize_wheel_version(raw: str) -> str:
    """Normalizes a Cargo semver or PEP 440 string (including local `+` tags) via `packaging`."""
    try:
        normalized = str(Version(raw.strip()))
    except InvalidVersion as exc:
        raise ValueError(f"invalid PEP 440 / wheel version: {raw!r}") from exc
    if "-" in normalized:
        raise ValueError(f"normalized wheel version must not contain '-': {normalized!r}")
    return normalized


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


def _read_cstr(buf: bytes, start: int, limit: int) -> str:
    if start < 0 or start >= limit:
        return ""
    end = buf.find(b"\x00", start, limit)
    if end < 0:
        end = limit
    return buf[start:end].decode("ascii", errors="replace")


def _parse_elf64_shared_info(data: bytes) -> tuple[int, set[str]]:
    """Returns `(e_machine, defined_dynamic_exports)` for a 64-bit ELF shared object."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] not in (1, 2):
        raise ValueError("not a 64-bit ELF binary")
    end = "<" if data[5] == 1 else ">"
    e_type, e_machine = struct.unpack_from(f"{end}HH", data, 16)
    if e_type != 3:  # ET_DYN
        raise ValueError(f"unexpected ELF e_type={e_type} (expected a shared object)")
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
        if sh_type != 11:  # SHT_DYNSYM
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


_FORBIDDEN_CUDA_NEEDED_PREFIXES = ("libcuda", "libcudart", "libnccl", "libnvidia")
_PJRT_CUDA_REQUIRED_SYMBOLS = frozenset(
    {
        "GetPjrtApi",
        "rime_pjrt_memory_plan_lookup",
        "rime_pjrt_memory_plan_bytes",
        "rime_pjrt_free_memory_plan_bytes",
    }
)
_JAX_PLUGINS_ENTRY_POINTS = "[jax_plugins]\nrime_cuda = rime._pjrt_cuda\n"


def _parse_elf64_dynamic(data: bytes) -> tuple[str | None, set[str]]:
    """Returns `(dt_soname, dt_needed_names)` of a 64-bit ELF shared object."""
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
    soname: str | None = None
    needed: set[str] = set()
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
            if d_tag == 1:  # DT_NEEDED
                name = _read_cstr(data, str_off + d_val, str_off + str_size)
                if name:
                    needed.add(name)
            elif d_tag == 14:  # DT_SONAME
                soname = _read_cstr(data, str_off + d_val, str_off + str_size)
            pos += ent_sz
    return soname, needed


def verify_xla_cdylib(lib_path: Path, arch: str, *, required_symbols: frozenset[str]) -> bytes:
    """Validates a Linux `librime_xla.so` cdylib: ELF64 arch, unversioned `DT_SONAME=librime_xla.so`,
    and exact dynamic function export set equal to `required_symbols` (derived from `rime_xla.h`)."""
    data = lib_path.read_bytes()
    e_machine, exports = _parse_elf64_shared_info(data)
    if e_machine != _ELF_MACHINE_BY_ARCH[arch]:
        raise ValueError(f"{lib_path} ELF machine {e_machine} disagrees with arch {arch!r}")
    soname, _ = _parse_elf64_dynamic(data)
    if soname != "librime_xla.so":
        raise ValueError(f"{lib_path} DT_SONAME is {soname!r}, expected 'librime_xla.so'")
    if exports != required_symbols:
        missing = sorted(required_symbols - exports)
        extra = sorted(exports - required_symbols)
        raise ValueError(
            f"{lib_path} dynamic export set mismatch: missing={missing} extra={extra}"
        )
    return data


def verify_pjrt_cuda_cdylib(lib_path: Path, arch: str) -> bytes:
    """Validates a Linux `librime_pjrt_cuda.so` cdylib: ELF64 arch, `DT_SONAME=librime_pjrt_cuda.so`,
    exact dynamic export set `_PJRT_CUDA_REQUIRED_SYMBOLS`, and zero hard `DT_NEEDED` dependencies on CUDA/NCCL
    driver libraries so CPU-only hosts can `dlopen` it for deviceless offline compilation."""
    data = lib_path.read_bytes()
    e_machine, exports = _parse_elf64_shared_info(data)
    if e_machine != _ELF_MACHINE_BY_ARCH[arch]:
        raise ValueError(f"{lib_path} ELF machine {e_machine} disagrees with arch {arch!r}")
    soname, needed = _parse_elf64_dynamic(data)
    if soname != "librime_pjrt_cuda.so":
        raise ValueError(f"{lib_path} DT_SONAME is {soname!r}, expected 'librime_pjrt_cuda.so'")
    if exports != _PJRT_CUDA_REQUIRED_SYMBOLS:
        missing = sorted(_PJRT_CUDA_REQUIRED_SYMBOLS - exports)
        extra = sorted(exports - _PJRT_CUDA_REQUIRED_SYMBOLS)
        raise ValueError(
            f"{lib_path} dynamic export set mismatch: missing={missing} extra={extra}"
        )
    forbidden = sorted(
        dep for dep in needed if dep.startswith(_FORBIDDEN_CUDA_NEEDED_PREFIXES)
    )
    if forbidden:
        raise ValueError(
            f"{lib_path} must load CUDA/NCCL dynamically via dlopen, not DT_NEEDED: {forbidden}"
        )
    return data


def default_platform_tag(*, glibc: str | None = None) -> str:
    arch = _canonical_arch()
    if glibc:
        maj, minor = _parse_glibc(glibc)
        return f"manylinux_{maj}_{minor}_{arch}"
    return f"linux_{arch}"


def verify_extension_binary(ext_path: Path, plat_tag: str, *, glibc: str | None, data: bytes) -> str:
    """Validates the CPU arch and `PyInit__rime` export of the extension's bytes `data` against the wheel's
    `plat_tag`, and the tag against the `glibc` asked for; returns the tag's arch."""
    ml = _parse_manylinux_tag(plat_tag)
    if glibc is not None and (ml is None or _parse_glibc(glibc) != ml[0]):
        raise ValueError(
            f"--glibc {glibc!r} requires a matching manylinux_* platform tag, got {plat_tag!r}"
        )
    plain = re.fullmatch(r"linux_(x86_64|aarch64)", plat_tag)
    if ml is None and plain is None:
        raise ValueError(f"unsupported platform tag: {plat_tag!r}")
    arch = ml[1] if ml is not None else plain[1]
    e_machine, exports = _parse_elf64_shared_info(data)
    if e_machine != _ELF_MACHINE_BY_ARCH[arch]:
        raise ValueError(f"{ext_path} ELF machine {e_machine} disagrees with {plat_tag!r}")
    if "PyInit__rime" not in exports:
        raise ValueError(f"{ext_path} does not export dynamic symbol PyInit__rime")
    return arch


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


def built_libraries(
    repo_root: Path, work_dir: Path, crates: list[str], *, glibc: str | None
) -> dict[str, Path]:
    """Builds `crates` in one `tools/build_rust.sh` invocation so Cargo pipelines their shared libraries
    in parallel against one synced source tree and target directory."""
    expected = {
        "rime-py": "_rime.abi3.so",
        "rime-xla": "librime_xla.so",
        "rime-pjrt-cuda": "librime_pjrt_cuda.so",
    }
    for crate in crates:
        if crate not in expected:
            raise ValueError(f"unsupported wheel crate: {crate!r}")
    env = {**os.environ, "DEW_RUST_DESTINATION": str(work_dir)}
    if len(crates) == 1:
        env["DEW_RUST_CRATE"] = crates[0]
        env.pop("DEW_RUST_CRATES", None)
    else:
        env["DEW_RUST_CRATES"] = " ".join(crates)
        env.pop("DEW_RUST_CRATE", None)
    if glibc:
        env["DEW_RUST_GLIBC"] = glibc
    work_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["sh", str(repo_root / "tools" / "build_rust.sh")], cwd=repo_root, env=env, check=True)
    return {crate: work_dir / expected[crate] for crate in crates}


def built_library(repo_root: Path, work_dir: Path, crate: str, name: str, *, glibc: str | None) -> Path:
    """`crate`'s shared library `name`, by `tools/build_rust.sh`."""
    built = built_libraries(repo_root, work_dir, [crate], glibc=glibc)[crate]
    if built.name != name:
        raise ValueError(f"crate {crate!r} produced {built.name!r}, expected {name!r}")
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
    prebuilt_pjrt_cuda_lib: Path | None = None,
    platform_tag: str | None = None,
    glibc: str | None = None,
    version_override: str | None = None,
) -> WheelOutputs:
    raw_version = version_override if version_override is not None else workspace_version(repo_root)
    version = normalize_wheel_version(raw_version)
    out_dir.mkdir(parents=True, exist_ok=True)

    if prebuilt_ext is not None and prebuilt_xla_lib is None:
        raise ValueError(
            "wheel packaging with --prebuilt-ext requires --prebuilt-xla-lib "
            "(librime_xla.so must always be bundled)"
        )
    if prebuilt_ext is not None and prebuilt_pjrt_cuda_lib is None:
        raise ValueError(
            "wheel packaging with --prebuilt-ext requires --prebuilt-pjrt-cuda-lib "
            "(librime_pjrt_cuda.so must always be bundled)"
        )
    with tempfile.TemporaryDirectory(prefix=".rime_ext_build_", dir=out_dir) as build_dir:
        build_path = Path(build_dir)
        missing_crates = [
            crate
            for crate, prebuilt in (
                ("rime-py", prebuilt_ext),
                ("rime-xla", prebuilt_xla_lib),
                ("rime-pjrt-cuda", prebuilt_pjrt_cuda_lib),
            )
            if prebuilt is None
        ]
        built_map = (
            built_libraries(repo_root, build_path, missing_crates, glibc=glibc)
            if missing_crates
            else {}
        )
        ext_src = prebuilt_ext or built_map["rime-py"]
        ext_bytes = ext_src.read_bytes()
        plat_tag = platform_tag or default_platform_tag(glibc=glibc)
        arch = verify_extension_binary(ext_src, plat_tag, glibc=glibc, data=ext_bytes)
        xla_src = prebuilt_xla_lib or built_map["rime-xla"]
        xla_lib_bytes = verify_xla_cdylib(
            xla_src, arch, required_symbols=required_c_abi_symbols(repo_root)
        )
        pjrt_cuda_src = prebuilt_pjrt_cuda_lib or built_map["rime-pjrt-cuda"]
        pjrt_cuda_bytes = verify_pjrt_cuda_cdylib(pjrt_cuda_src, arch)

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
        ("rime/_rime.abi3.so", ext_bytes, True),
        ("rime/librime_xla.so", xla_lib_bytes, True),
        ("rime/librime_pjrt_cuda.so", pjrt_cuda_bytes, True),
        ("rime/_pjrt_cuda.py", (pkg_dir / "_pjrt_cuda.py").read_bytes(), False),
        ("rime/__init__.py", init_text.encode("utf-8"), False),
        ("rime/py.typed", (pkg_dir / "py.typed").read_bytes(), False),
        # What sources each exported name, librime_xla.so, and librime_pjrt_cuda.so rest on.
        (
            "rime/parts.json",
            table_bytes(
                repo_root,
                library=xla_lib_bytes,
                prebuilt_library=prebuilt_xla_lib is not None,
                pjrt_cuda=pjrt_cuda_bytes,
                prebuilt_pjrt_cuda=prebuilt_pjrt_cuda_lib is not None,
                extension=ext_bytes if prebuilt_ext else None,
            ),
            False,
        ),
        (f"{dist_info}/METADATA", metadata_bytes, False),
        (f"{dist_info}/WHEEL", wheel_info_bytes, False),
        (f"{dist_info}/entry_points.txt", _JAX_PLUGINS_ENTRY_POINTS.encode("utf-8"), False),
        (f"{dist_info}/licenses/LICENSE", _find_apache_license(repo_root), False),
        (f"{dist_info}/licenses/highs-LICENSE", _find_highs_license(repo_root), False),
    ]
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


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("artifact", choices=["wheel"])
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prebuilt-ext", type=Path, default=None)
    parser.add_argument("--prebuilt-xla-lib", type=Path, default=None)
    parser.add_argument("--prebuilt-pjrt-cuda-lib", type=Path, default=None)
    parser.add_argument("--platform-tag", type=str, default=None)
    parser.add_argument("--glibc", type=str, default=None)
    parser.add_argument("--version", type=str, default=None)
    args = parser.parse_args(argv)
    built = package_wheel(
        args.repo_root.resolve(),
        args.out_dir.resolve(),
        prebuilt_ext=args.prebuilt_ext.resolve() if args.prebuilt_ext else None,
        prebuilt_xla_lib=args.prebuilt_xla_lib.resolve() if args.prebuilt_xla_lib else None,
        prebuilt_pjrt_cuda_lib=(
            args.prebuilt_pjrt_cuda_lib.resolve() if args.prebuilt_pjrt_cuda_lib else None
        ),
        platform_tag=args.platform_tag,
        glibc=args.glibc,
        version_override=args.version,
    )
    sys.stdout.write(f"wheel={built.wheel_path}\nsha256={built.sha256_hex}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
