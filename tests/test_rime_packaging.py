"""Behavioral CLI tests for standalone Rime wheel and `@rime_xla` Bzlmod release packaging."""

from __future__ import annotations

import ast
import base64
import contextlib
import errno
import hashlib
import importlib
import importlib.util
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
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE_SCRIPT = ROOT / "rust" / "packaging" / "release.py"
EXPORT_SCRIPT = ROOT / "rust" / "packaging" / "export_standalone.py"


def _c_abi_symbols_from_header() -> tuple[str, ...]:
    header = ROOT / "rust" / "crates" / "rime-xla" / "include" / "rime_xla.h"
    stripped = re.sub(
        r"/\*.*?\*/|//[^\n]*", "", header.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    syms = tuple(
        sorted(
            re.findall(
                r"^[A-Za-z_][A-Za-z0-9_* \t]+?[ \t]+(rime_xla_[a-z0-9_]+)[ \t]*\(",
                stripped,
                re.MULTILINE,
            )
        )
    )
    assert syms
    return syms


_C_ABI_SYMBOLS: tuple[str, ...] = _c_abi_symbols_from_header()


def _live_extension_path(tmp_path: Path) -> Path:
    if importlib.util.find_spec("_rime") is not None:
        mod = importlib.import_module("_rime")
        ext_file = getattr(mod, "__file__", None)
        if isinstance(ext_file, str):
            ext_path = Path(ext_file)
            if ext_path.is_file() and ext_path.stat().st_size > 0:
                return ext_path
    # Clean standalone tree with no top-level `_rime`: build the standalone wheel once and unpack
    # its package-private extension for wheel-packager probes.
    _, built, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "_bootstrap_whl")
    )
    unp = tmp_path / "_bootstrap_unp"
    with zipfile.ZipFile(Path(built["wheel"]), "r") as zf:
        zf.extractall(unp)
    ext_name = "_rime.pyd" if sys.platform == "win32" else "_rime.abi3.so"
    ext_path = unp / "rime" / ext_name
    assert ext_path.is_file() and ext_path.stat().st_size > 0
    return ext_path


def _run_release(
    *args: str, check: bool = True, env: dict[str, str] | None = None
) -> tuple[int, dict[str, str], str]:
    res = subprocess.run(
        [sys.executable, str(RELEASE_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"release.py {' '.join(args)} failed (exit {res.returncode}):\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    out: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return res.returncode, out, res.stderr


def _workspace_version() -> str:
    data = tomllib.loads((ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    version = data["workspace"]["package"]["version"]
    assert isinstance(version, str)
    return version


def _verify_complete_wheel_record(zf: zipfile.ZipFile, dist_info: str) -> None:
    record_name = f"{dist_info}/RECORD"
    record_lines = zf.read(record_name).decode("utf-8").splitlines()
    assert record_lines, "RECORD must not be empty"
    seen: list[str] = []
    for line in record_lines:
        fname, digest_field, size_field = line.split(",")
        seen.append(fname)
        if fname == record_name:
            assert digest_field == "" and size_field == ""
            continue
        payload = zf.read(fname)
        expected_b64 = (
            base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
        )
        assert digest_field == f"sha256={expected_b64}"
        assert int(size_field) == len(payload)
    assert len(seen) == len(set(seen)), "duplicate RECORD entries"
    assert set(seen) == set(zf.namelist()), "RECORD does not match complete wheel membership"


def _build_synthetic_pe_dll(*, export_name: bytes | None) -> bytes:
    buf = bytearray(0x400)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    buf[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", buf, 0x84, 0x8664, 1, 0, 0, 0, 240, 0x2002)
    struct.pack_into("<H", buf, 0x98, 0x20B)
    struct.pack_into("<I", buf, 0x98 + 108, 16)
    struct.pack_into("<II", buf, 0x98 + 112, 0x1000, 0x100)
    sec_off = 0x98 + 240
    buf[sec_off : sec_off + 8] = b".edata\0\0"
    struct.pack_into("<IIII", buf, sec_off + 8, 0x200, 0x1000, 0x200, 0x200)
    if export_name is not None:
        struct.pack_into("<I", buf, 0x200 + 24, 1)
        struct.pack_into("<I", buf, 0x200 + 32, 0x1040)
        struct.pack_into("<I", buf, 0x240, 0x1080)
        buf[0x280 : 0x280 + len(export_name) + 1] = export_name + b"\0"
    return bytes(buf)


def _build_synthetic_macho(
    *,
    filetype: int,
    cputype: int = 0x0100000C,
    minos: tuple[int, int] | None = None,
    text_syms: tuple[bytes, ...] = (),
    data_syms: tuple[bytes, ...] = (),
) -> bytes:
    """Builds a minimal 64-bit Mach-O binary (`MH_OBJECT=1` or `MH_DYLIB=6`) with a real
    `LC_SEGMENT_64` defining section 1 (`__TEXT,__text`, instruction flags) and section 2
    (`__DATA,__data`, non-instruction flags), plus optional `LC_BUILD_VERSION` and `LC_SYMTAB`."""
    cmds: list[bytes] = []
    if text_syms or data_syms:
        text_sec = (
            b"__text".ljust(16, b"\x00")
            + b"__TEXT".ljust(16, b"\x00")
            + struct.pack("<QQIIIIIII", 0, 16, 0, 2, 0, 0, 0x80000400, 0, 0)
            + struct.pack("<I", 0)
        )
        data_sec = (
            b"__data".ljust(16, b"\x00")
            + b"__DATA".ljust(16, b"\x00")
            + struct.pack("<QQIIIIIII", 16, 16, 0, 2, 0, 0, 0, 0, 0)
            + struct.pack("<I", 0)
        )
        assert len(text_sec) == 80 and len(data_sec) == 80
        seg_cmdsize = 72 + 160
        seg = (
            struct.pack("<II", 0x19, seg_cmdsize)
            + b"".ljust(16, b"\x00")
            + struct.pack("<QQQQiiII", 0, 32, 0, 0, 7, 5, 2, 0)
            + text_sec
            + data_sec
        )
        assert len(seg) == seg_cmdsize
        cmds.append(seg)
    if minos is not None:
        minos_word = (minos[0] << 16) | (minos[1] << 8)
        cmds.append(struct.pack("<IIIIII", 0x32, 24, 1, minos_word, minos_word, 0))
    all_syms = [(s, 1) for s in text_syms] + [(s, 2) for s in data_syms]
    strtab, nlists = bytearray(b"\x00"), bytearray()
    for sym, n_sect in all_syms:
        off = len(strtab)
        strtab.extend(sym + b"\x00")
        nlists.extend(struct.pack("<IBBHQ", off, 0x0F, n_sect, 0, 0))
    has_symtab = bool(all_syms)
    sizeofcmds = sum(len(c) for c in cmds) + (24 if has_symtab else 0)
    ncmds = len(cmds) + (1 if has_symtab else 0)
    if has_symtab:
        symoff = 32 + sizeofcmds
        stroff = symoff + len(nlists)
        cmds.append(struct.pack("<IIIIII", 0x2, 24, symoff, len(all_syms), stroff, len(strtab)))
    hdr = b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIIII", cputype, 0, filetype, ncmds, sizeofcmds, 0, 0)
    return hdr + b"".join(cmds) + bytes(nlists) + bytes(strtab)


def _build_synthetic_elf64_obj(
    *,
    e_machine: int = 62,
    syms: tuple[tuple[bytes, int, int], ...] = (),
) -> bytes:
    """Builds a minimal ELF64 `ET_REL` object with section 1 `.text` (`SHF_EXECINSTR`), section 2
    `.data` (non-exec), section 3 `.strtab`, and section 4 `SHT_SYMTAB`. Each entry in `syms` is
    `(name, st_type, st_shndx)` with global binding (`STB_GLOBAL = 1`)."""
    strtab = bytearray(b"\x00")
    symtab = bytearray(24)  # null symbol 0
    for name, st_type, st_shndx in syms:
        name_off = len(strtab)
        strtab.extend(name + b"\x00")
        symtab.extend(struct.pack("<IBBHQQ", name_off, (1 << 4) | st_type, 0, st_shndx, 0, 4))
    str_off = 64
    sym_off = str_off + len(strtab)
    shoff = sym_off + len(symtab)
    shdrs = (
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)  # 0: SHT_NULL
        + struct.pack("<IIQQQQIIQQ", 0, 1, 0x6, 0, 64, 4, 0, 0, 4, 0)  # 1: .text (ALLOC|EXECINSTR)
        + struct.pack("<IIQQQQIIQQ", 0, 1, 0x3, 0, 64, 4, 0, 0, 4, 0)  # 2: .data (ALLOC|WRITE)
        + struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)  # 3: .strtab
        + struct.pack("<IIQQQQIIQQ", 0, 2, 0, 0, sym_off, len(symtab), 3, 1, 8, 24)  # 4: .symtab
    )
    ehdr = (
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9
        + struct.pack("<HHIQQQIHHHHHH", 1, e_machine, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 5, 0)
    )
    assert len(ehdr) == 64
    return ehdr + bytes(strtab) + bytes(symtab) + shdrs


def _build_synthetic_elf64_cdylib(
    *,
    e_machine: int = 62,
    soname: bytes = b"librime_xla.so",
    syms: tuple[bytes, ...] | None = None,
) -> bytes:
    """Builds a minimal ELF64 `ET_DYN` shared object with `.text`, `.dynstr`, `.dynsym`, and
    `.dynamic` (`DT_SONAME`), exercising `verify_xla_cdylib` across host platforms."""
    if syms is None:
        syms = tuple(s.encode("ascii") for s in _C_ABI_SYMBOLS)
    dynstr = bytearray(b"\x00")
    soname_off = len(dynstr)
    dynstr.extend(soname + b"\x00")
    dynsym = bytearray(24)  # null symbol 0
    for name in syms:
        name_off = len(dynstr)
        dynstr.extend(name + b"\x00")
        dynsym.extend(struct.pack("<IBBHQQ", name_off, (1 << 4) | 2, 0, 1, 0, 4))
    dynamic = struct.pack("<qQ", 14, soname_off) + struct.pack("<qQ", 0, 0)
    dynstr_off = 64
    dynsym_off = dynstr_off + len(dynstr)
    dynamic_off = dynsym_off + len(dynsym)
    shoff = dynamic_off + len(dynamic)
    shdrs = (
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)  # 0: SHT_NULL
        + struct.pack("<IIQQQQIIQQ", 0, 1, 0x6, 0, 64, 4, 0, 0, 4, 0)  # 1: .text
        + struct.pack("<IIQQQQIIQQ", 0, 3, 0x2, 0, dynstr_off, len(dynstr), 0, 0, 1, 0)  # 2: .dynstr
        + struct.pack("<IIQQQQIIQQ", 0, 11, 0x2, 0, dynsym_off, len(dynsym), 2, 1, 8, 24)  # 3: .dynsym
        + struct.pack("<IIQQQQIIQQ", 0, 6, 0x3, 0, dynamic_off, len(dynamic), 2, 0, 8, 16)  # 4: .dynamic
    )
    ehdr = (
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9
        + struct.pack("<HHIQQQIHHHHHH", 3, e_machine, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 5, 0)
    )
    return ehdr + bytes(dynstr) + bytes(dynsym) + dynamic + shdrs


def _host_xla_cdylib_args(tmp_path: Path) -> list[str]:
    if sys.platform != "linux":
        return []
    e_machine = 62 if platform.machine().lower() in ("x86_64", "amd64") else 183
    so_path = tmp_path / f"synth_librime_xla_{e_machine}.so"
    if not so_path.is_file():
        so_path.write_bytes(_build_synthetic_elf64_cdylib(e_machine=e_machine))
    return ["--prebuilt-xla-lib", str(so_path)]


def _build_ar_member(name: str, body: bytes) -> bytes:
    raw = name.encode("ascii")
    if len(raw) > 16 or "/" in name:
        padded = raw + b"\x00" * ((4 - len(raw) % 4) % 4)
        nf, data = f"#1/{len(padded)}".ljust(16).encode("ascii"), padded + body
    else:
        nf, data = name.ljust(16).encode("ascii"), body
    hdr = nf + b"0           0     0     100644  " + f"{len(data):<10}".encode("ascii") + b"`\n"
    return hdr + data + (b"\n" if len(data) & 1 else b"")


def _assert_wheel_isolated_and_coexistence_pickle(
    wheel_path: Path, ext_path: Path, tmp_path: Path
) -> None:
    unpack = tmp_path / "site-packages"
    with zipfile.ZipFile(wheel_path, "r") as zf:
        zf.extractall(unpack)

    # `-I -S` removes host site-packages completely: zero `dew`, zero top-level `_rime`,
    # package-private `rime._rime`, every `rime/__init__.pyi` export exists at runtime, and full
    # `pickle` round-trip succeeds without aliasing `_rime`.
    iso_probe = (
        "import ast, importlib.util, pathlib, pickle, sys; sys.path.insert(0, sys.argv[1]); "
        "assert importlib.util.find_spec('dew') is None; "
        "assert importlib.util.find_spec('_rime') is None; "
        "import rime; "
        "assert pathlib.Path(rime._native.__file__).parent == pathlib.Path(sys.argv[1]) / 'rime'; "
        "pyi_tree = ast.parse((pathlib.Path(sys.argv[1]) / 'rime' / '__init__.pyi').read_text()); "
        "reexports = [a.name for n in pyi_tree.body if isinstance(n, ast.ImportFrom) for a in n.names]; "
        "assert reexports and all(hasattr(rime, name) for name in reexports); "
        "import types; "
        "t = rime.facts_catalog_targets()['sm103']; "
        "assert type(t).__module__ == 'rime._rime' and t.generation == 'sm103'; "
        "assert t.clocked[t.device_kind]['tmem_load'] is None; "
        "t_partial = t.replace(clocked={t.device_kind: {'step': 1e-6}}); "
        "assert t_partial.clocked[t.device_kind]['tmem_load'] is None and t_partial.semantic_key() != t.semantic_key(); "
        "base_clk = dict(t.clocks()); base_clk.pop('tmem_load'); "
        "t_ns_base = t.replace(clocked={t.device_kind: types.SimpleNamespace(**base_clk)}); "
        "assert t_ns_base.clocked[t.device_kind]['tmem_load'] is None and t_ns_base.semantic_key() == t.semantic_key(); "
        "t_ns_tmem = t.replace(clocked={t.device_kind: types.SimpleNamespace(**base_clk, tmem_load=(9e-8, 2.5e-12))}); "
        "assert t_ns_tmem.clocked[t.device_kind]['tmem_load'] == (9e-8, 2.5e-12) and t_ns_tmem.semantic_key() != t.semantic_key(); "
        "bad_ns_rejected = False\n"
        "try:\n"
        "    t.replace(clocked={t.device_kind: types.SimpleNamespace(foo=1)})\n"
        "except AttributeError:\n"
        "    bad_ns_rejected = True\n"
        "assert bad_ns_rejected; "
        "bad_tmem_rejected = False\n"
        "try:\n"
        "    t.replace(clocked={t.device_kind: types.SimpleNamespace(**base_clk, tmem_load='bad')})\n"
        "except TypeError:\n"
        "    bad_tmem_rejected = True\n"
        "assert bad_tmem_rejected; "
        "raw = pickle.dumps(t); assert b'rime._rime' in raw; "
        "rt = pickle.loads(raw); assert rt == t and type(rt) is rime.TargetHandle; "
        "st = t.to_state_dict(); "
        "assert st['schema_version'] == rime.TargetHandle.STATE_SCHEMA_VERSION == 1; "
        "rt_st = rime.TargetHandle.from_state_dict(st); "
        "assert rt_st == t and rt_st.provenance == t.provenance; "
        "assert rime.TargetHandle.from_state_dict(types.MappingProxyType(st)) == t; "
        "t_mod = t.replace(multiprocessors=114, memory=128_000_000_000); "
        "assert rime.TargetHandle.from_state_dict(t_mod.to_state_dict()) == t_mod; "
        "assert rt_st.replace(multiprocessors=114).provenance == t.replace(multiprocessors=114).provenance; "
        "st_no_ver = dict(st); st_no_ver.pop('schema_version'); "
        "st_no_sms = dict(st); st_no_sms.pop('multiprocessors'); "
        "st_bad_link = {**st, 'host_links': {'NVIDIA A100': True}}; "
        "st_bad_peak = {**st, 'dense_peaks': {t.device_kind: {'16bit': True}}}; "
        "st_bad_meas = {**st, 'measured': {t.device_kind: {**st['measured'].get(t.device_kind, {}), 'fixed': True}}}; "
        "st_bad_clk = {**st, 'clocked': {t.device_kind: {**st['clocked'].get(t.device_kind, {}), 'step': False}}}\n"
        "for bad_st in ({**st, 'unknown_field': 1}, st_no_ver, st_no_sms, {**st, 'schema_version': 99}, {**st, 'schema_version': True}, {**st, 'memory': True}, {**st, 'shared_limit': False}, {**st, 'multiprocessors': True}, {**st, 'clock_hz': True}, st_bad_link, st_bad_peak, st_bad_meas, st_bad_clk):\n"
        "    ok = False\n"
        "    try:\n"
        "        rime.TargetHandle.from_state_dict(bad_st)\n"
        "    except ValueError:\n"
        "        ok = True\n"
        "    assert ok, f'expected ValueError for {bad_st!r}'\n"
        "bad_nonmap = False\n"
        "try:\n"
        "    rime.TargetHandle.from_state_dict([('generation', 'sm103')])\n"
        "except TypeError:\n"
        "    bad_nonmap = True\n"
        "assert bad_nonmap; "
        "assert 'rime_gemm_bf16_' in rime.codegen_emit_stage4_gemm_ptx('sm_103a', 128, 128, 128)['symbol']; "
        "sids = rime.algebra_schema_ids(); "
        "assert set(sids['ctor_sorts']) == set(sids['ctors']) and sids['ctor_sorts']['TermLeaf'] == 'Term'; "
        "assert sids['node_tags'] == {'Int': 0, 'Float': 1, 'Str': 2, 'IntVec': 3, 'TermVec': 4, 'Ctor': 5}; "
        "assert sids['seed_tags'] == {'Set': 0, 'Fact': 1, 'Union': 2}; "
        "assert sids['dag_tags'] == {'Int': 0, 'Float': 1, 'Str': 2, 'VecEmpty': 3, 'VecOf': 4, 'Ctor': 5, 'PrimCtor': 6}; "
        "cs = rime.CanonSession(); "
        "n = cs.alloc_node(rime.NODE_KINDS.STR, b'cfg'); "
        "ck = cs.finalize_config_key(domain='rime.smoke.cfg', root=n); "
        "assert ck == rime.derive_config_key('rime.smoke.cfg', rime.CANON_VERSION, cs.finalize_digest_bytes(root=n).hex(), False); "
        "bad_tie = False\n"
        "try:\n"
        "    rime.derive_config_key('rime.smoke.cfg', rime.CANON_VERSION, cs.finalize_digest_bytes(root=n).hex(), True)\n"
        "except ValueError:\n"
        "    bad_tie = True\n"
        "assert bad_tie; "
        "pb = rime.derive_program_binding_key('t', 'i', 'o', ['bf16[32]'], [('b', '2'), ('a', '1')], [('k', 'v')], ['c0']); "
        "assert pb == rime.derive_program_binding_key('t', 'i', 'o', ['bf16[32]'], [('a', '1'), ('b', '2')], [('k', 'v')], ['c0']); "
        "assert rime.derive_placed_program_key(pb, [0, 1]) != rime.derive_placed_program_key(pb, [1, 0]); "
        "rp = rime.derive_rung_program_key(5, 'tr', ['c0'], [1, 2], [('fsdp', 4), ('tp', 2)], 'sm103a', [('jax', '0.12')], [], 'auto'); "
        "assert rp != rime.derive_rung_program_key(5, 'tr', ['c0'], [1, 2], [('tp', 2), ('fsdp', 4)], 'sm103a', [('jax', '0.12')], [], 'auto'); "
        "assert rime.derive_rung_record_key(rp, ['B', 'A', 'B'], ['--a', '--b']) == rime.derive_rung_record_key(rp, ['A', 'B'], ['--a', '--b']); "
        "assert rime.derive_rung_record_key(rp, ['A'], ['--a', '--b']) != rime.derive_rung_record_key(rp, ['A'], ['--a --b']); "
        "ak = rime.derive_ahead_artifact_key('sm103a', 8, [('fsdp', 4), ('tp', 2)], 'jaxlib-0.12.2+cu13', pb); "
        "assert ak != rime.derive_ahead_artifact_key('sm103a', 8, [('tp', 2), ('fsdp', 4)], 'jaxlib-0.12.2+cu13', pb); "
        "assert ak != rime.derive_ahead_artifact_key('sm103a', 8, [('fsdp', 4), ('tp', 2)], 'jaxlib-0.12.3+cu13', pb); "
        "assert ak != rime.derive_ahead_artifact_key('sm103a', 8, [('fsdp', 4), ('tp', 2)], 'jaxlib-0.12.2+cu13', pb, topology_digest=''); "
        "import math, types; "
        "low_f = [0.0] * 23; low_f[13] = 0.15; low_f[21] = 1.0; "
        "high_f = [0.0] * 23; high_f[13] = 0.92; high_f[21] = 1.0; "
        "eight_obs = [('b200', 'gemm', 1e-4, 1.65e-4 if i % 2 else 0.85e-4, high_f if i % 2 else low_f, None, f'g{i // 2}') for i in range(8)]; "
        "c8 = rime.ResidualCalibrator.fit(eight_obs, gbdt_ranking_weight=50.0); "
        "assert not c8.has_gbdt and not c8.has_learned_splits and not c8.gbdt_active_for('b200', 'gemm', high_f); "
        "c8_split = rime.ResidualCalibrator.fit(eight_obs, gbdt_min_samples_leaf=2, gbdt_ranking_weight=2.0, gbdt_ranking_sigma=2.0); "
        "assert c8_split.has_gbdt and c8_split.has_learned_splits and c8_split.gbdt_active_for('b200', 'gemm', high_f); "
        "assert rime.ResidualCalibrator.from_dict(c8_split.to_dict()) == c8_split; "
        "assert pickle.loads(pickle.dumps(c8_split)) == c8_split; "
        "rk_obs = []\n"
        "for g in range(16):\n"
        "    sc = ((g % 4) - 1.5) * 0.2\n"
        "    for f13, f10, lp, res in ((0.10, 0.0, 0.08 + sc, -0.05), (0.90, 0.0, sc, 0.25), (0.50, 0.1, 1.2 + sc, -0.45), (0.50, 0.9, 2.0 + sc, 0.55), (0.50, 0.2, 2.8 + sc, -0.40), (0.50, 0.8, 3.6 + sc, 0.50)):\n"
        "        fv = [0.0] * 23; fv[13] = f13; fv[10] = f10; fv[21] = 1.0\n"
        "        ps = 1e-4 * math.exp(lp); rk_obs.append(('b200', 'gemm', ps, ps * math.exp(res), fv, None, f'sg{g}'))\n"
        "q_fast = [0.0] * 23; q_fast[13] = 0.10; q_fast[21] = 1.0; "
        "q_spill = [0.0] * 23; q_spill[13] = 0.90; q_spill[21] = 1.0; "
        "c_l2 = rime.ResidualCalibrator.fit(rk_obs, gbdt_members=8, gbdt_max_trees=3, gbdt_learning_rate=0.15, gbdt_max_leaf_nodes=2, gbdt_max_depth=1, gbdt_min_samples_leaf=4, gbdt_ranking_weight=0.0, gbdt_seed=42); "
        "c_lm = rime.ResidualCalibrator.fit(rk_obs, gbdt_members=8, gbdt_max_trees=3, gbdt_learning_rate=0.15, gbdt_max_leaf_nodes=2, gbdt_max_depth=1, gbdt_min_samples_leaf=4, gbdt_ranking_weight=6.0, gbdt_ranking_sigma=3.0, gbdt_seed=42); "
        "pf = 1e-4 * math.exp(0.08); "
        "assert c_l2.predict(1e-4, 'b200', 'gemm', q_spill).mu_seconds < c_l2.predict(pf, 'b200', 'gemm', q_fast).mu_seconds; "
        "assert c_lm.predict(pf, 'b200', 'gemm', q_fast).mu_seconds < c_lm.predict(1e-4, 'b200', 'gemm', q_spill).mu_seconds; "
        "prof = rime.NodeSiliconProfile.from_probe('b300', 1828.8); "
        "assert abs(prof.clock_scale - 0.9) < 1e-3 and pickle.loads(pickle.dumps(prof)) == prof; "
        "assert rime.NodeSiliconProfile.from_dict(types.MappingProxyType(prof.to_dict())) == prof; "
        "bad_prof = dict(prof.to_dict(), measured_clock_mhz=1016.0); "
        "tamper_rejected = False\n"
        "try:\n"
        "    rime.NodeSiliconProfile.from_dict(bad_prof)\n"
        "except ValueError:\n"
        "    tamper_rejected = True\n"
        "assert tamper_rejected; "
        "p0 = rime.ResidualEstimate.from_lognormal(1e-4, -9.21034, 0.35); "
        "p1 = rime.ResidualEstimate.from_lognormal(1.1e-4, -9.11503, 0.35); "
        "fused, fsel = rime.facts_refine_finalists_with_oracle([p0, p1, None], [(280000, 2000.0, 0.05), (184000, 2000.0, 0.05), (500000, 2000.0, 0.05)], prof); "
        "assert fsel.best_regret_index == 1 and fused[1].log_sigma < 0.05 and abs(fused[2].log_sigma - 0.05) < 1e-12; "
        "prof_gap = rime.NodeSiliconProfile.from_probe('b300', 2032.0, launch_gap_seconds=2e-6); "
        "fg_none, _ = rime.facts_refine_finalists_with_oracle([None], [(2032, 2032.0, 0.05)], prof_gap); "
        "assert abs(math.exp(fg_none[0].log_mu) - 3.0e-6) < 1e-12; "
        "cat_b300 = rime.NodeSiliconProfile.catalog('b300'); "
        "fg_cat, _ = rime.facts_refine_finalists_with_oracle([None], [(2032, 2032.0, 0.05)], cat_b300); "
        "assert abs(math.exp(fg_cat[0].log_mu) - (1.0e-6 + cat_b300.spec_launch_gap_seconds)) < 1e-12; "
        "g_par = types.MappingProxyType({'node_features': [[0.2, 0.8], [0.1, 0.9]], 'edges': []}); "
        "g_ser = {'node_features': [[0.2, 0.8], [0.1, 0.9]], 'edges': [(0, 1)]}; "
        "rk = rime.GraphScheduleRanker.fit_listwise([(g_par, -9.0, -0.25, 'g0'), (g_ser, -9.05, 0.45, 'g0')], hidden_dim=8, num_mp_layers=1, epochs=40, learning_rate=1e-2, seed=1); "
        "assert rk.predict_log_residual(g_par) < rk.predict_log_residual(g_ser); "
        "assert rime.GraphScheduleRanker.from_dict(types.MappingProxyType(rk.to_dict())) == rk; "
        "assert pickle.loads(pickle.dumps(rk)) == rk; "
        "rp_plan = rime.remat_plan_schedule("
        "[{'storage_group': 0, 'start': 0, 'end': 7, 'bytes': 100}, "
        "{'storage_group': 1, 'start': 1, 'end': 6, 'bytes': 80, 'remat_unit': 0, 'forward_end': 2, 'recompute_start': 5}, "
        "{'storage_group': 2, 'start': 2, 'end': 5, 'bytes': 90, 'remat_unit': 1, 'forward_end': 3, 'recompute_start': 4}], "
        "[1.0, 5.0], 200, oracle_options=(('mip_rel_gap', 0.0),)); "
        "assert rp_plan['drop_units'] == [True, False] and rp_plan['peak_bytes'] == 190 and rp_plan['certified_optimal']; "
        "assert rime.remat_evaluate_schedule_peak("
        "[{'storage_group': 0, 'start': 0, 'end': 7, 'bytes': 100}, "
        "{'storage_group': 1, 'start': 1, 'end': 6, 'bytes': 80, 'remat_unit': 0, 'forward_end': 2, 'recompute_start': 5}, "
        "{'storage_group': 2, 'start': 2, 'end': 5, 'bytes': 90, 'remat_unit': 1, 'forward_end': 3, 'recompute_start': 4}], "
        "[1.0, 5.0], rp_plan['drop_units'])['peak_bytes'] == 190; "
        "missing_rec_rejected = False\n"
        "try:\n"
        "    rime.remat_plan_schedule([{'storage_group': 0, 'start': 0, 'end': 3, 'bytes': 100, 'remat_unit': 0, 'forward_end': 2}], [1.0], 100)\n"
        "except ValueError:\n"
        "    missing_rec_rejected = True\n"
        "assert missing_rec_rejected; "
        "ops6_no_t0 = [([0], [1], False), ([1], [2], False), ([2], [3], False), ([2, 3], [4], True), ([1, 4], [5], True), ([5], [6], True)]; "
        "b6 = [100, 120, 150, 200, 180, 90, 60]; "
        "dag_550_inf = False\n"
        "try:\n"
        "    rime.remat_plan_dag(ops6_no_t0, b6, [6], [(1, 2.5, 50)], 550)\n"
        "except ValueError:\n"
        "    dag_550_inf = True\n"
        "assert dag_550_inf; "
        "dag_630 = rime.remat_plan_dag(ops6_no_t0, b6, [6], [(1, 2.5, 50)], 630); "
        "assert dag_630['dropped_tensors'] == [1] and dag_630['peak_bytes'] == 630 and dag_630['replayed_peak_bytes'] == 630 and dag_630['certified_optimal']; "
        "assert rime.remat_replay_dag_peak(ops6_no_t0, b6, [6], [1], {1: 50}) == 630; "
        "dl = rime.remat_compute_dag_liveness([([0], [1], False), ([1], [2], True)], [10, 20, 30], [2]); "
        "assert dl['peak_bytes'] == 50 and dl['lifetimes'][1]['is_residual'] and dl['lifetimes'][1]['first_backward_use'] == 1 and dl['lifetimes'][2]['is_pinned_output']; "
        "cp = rime.remat_plan_chain([10.0, 1.0, 1.0, 1.0], 2); "
        "assert cp['total_forward_cost'] == 26.0 and cp['peak_checkpoints'] == 2; "
        "sh_out, sh_sp = rime.sharding_propagate_dot_general([('fsdp', 4), ('tp', 2)], [32, 64], {'dims': [['fsdp'], ['tp']]}, [64, 128], {'dims': [['tp'], []]}, lhs_contract=[1], rhs_contract=[0]); "
        "assert sh_out == [32, 128] and sh_sp['unreduced'] == ['tp']; "
        "rs_p = rime.sharding_plan_reshard([('fsdp', 4), ('tp', 2)], [32, 128], 2, sh_sp, {'dims': [['fsdp'], ['tp']]}); "
        "assert rs_p['ops'][0]['kind'] == 'reduce_scatter' and rs_p['total_comm_bytes_per_device'] == 1024; "
        "perm_p = rime.sharding_plan_reshard([('x', 2), ('y', 2)], [8], 2, {'dims': [['x', 'y']]}, {'dims': [['y', 'x']]}); "
        "assert len(perm_p['ops']) > 0 and perm_p['total_comm_bytes_per_device'] > 0; "
        "assert rime.sharding_simplify_singleton_gather([('fsdp', 2), ('sp', 4)], [1, 8, 64], {'dims': [[], ['sp'], []]}, 0, [4, 16], {'dims': [['fsdp'], []]}, bounds_mode='fill') is None; "
        "sg = rime.sharding_simplify_singleton_gather([('fsdp', 2), ('sp', 4)], [1, 8, 64], {'dims': [[], ['sp'], []]}, 0, [4, 16], {'dims': [['fsdp'], []]}, bounds_mode='clamp'); "
        "assert sg is not None and sg['out_shape'] == [4, 16, 8, 64] and sg['out_sharding']['dims'] == [['fsdp'], [], ['sp'], []]; "
        "assert '_rime' not in sys.modules and 'dew' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-S", "-c", iso_probe, str(unpack)], check=True)

    # Real two-binary coexistence: place a separate top-level `_rime` binary beside `dew/` in the
    # same site-packages dir, unpack `rime` wheel with zero filename overlap, pickle BOTH classes
    # cleanly in one process, then remove top-level `_rime` and verify `rime` stays intact.
    coexist = tmp_path / "coexist-site"
    (coexist / "dew").mkdir(parents=True)
    (coexist / "dew" / "__init__.py").write_text("MARKER = 'dew'\n", encoding="utf-8")
    top_ext = coexist / ("_rime.pyd" if sys.platform == "win32" else "_rime.abi3.so")
    shutil.copyfile(ext_path, top_ext)
    with zipfile.ZipFile(wheel_path, "r") as zf:
        assert not any(not name.startswith(("rime/", "rime-")) for name in zf.namelist())
        zf.extractall(coexist)
    coexist_probe = (
        "import pathlib, pickle, sys; sys.path.insert(0, sys.argv[1]); "
        "import dew, _rime, rime; assert dew.MARKER == 'dew'; "
        "assert pathlib.Path(_rime.__file__).parent == pathlib.Path(sys.argv[1]); "
        "assert pathlib.Path(rime._native.__file__).parent == pathlib.Path(sys.argv[1]) / 'rime'; "
        "assert rime.TargetHandle is not _rime.TargetHandle; "
        "assert _rime.TargetHandle.__module__ == '_rime'; "
        "assert rime.TargetHandle.__module__ == 'rime._rime'; "
        "dt = _rime.facts_catalog_targets()['sm103']; "
        "rt = rime.facts_catalog_targets()['sm103']; "
        "dt2 = pickle.loads(pickle.dumps(dt)); rt2 = pickle.loads(pickle.dumps(rt)); "
        "assert type(dt2) is _rime.TargetHandle and dt2 == dt; "
        "assert type(rt2) is rime.TargetHandle and rt2 == rt"
    )
    subprocess.run([sys.executable, "-I", "-S", "-c", coexist_probe, str(coexist)], check=True)
    top_ext.unlink()
    shutil.rmtree(coexist / "dew")
    subprocess.run([sys.executable, "-I", "-S", "-c", iso_probe, str(coexist)], check=True)


def _assert_cross_format_and_version_validation(ext_path: Path, tmp_path: Path) -> None:
    xla_args = _host_xla_cdylib_args(tmp_path)
    bogus = tmp_path / "bogus.so"
    bogus.write_bytes(b"not-an-elf-or-macho-or-pe")
    rc, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_ext"),
        "--prebuilt-ext", str(bogus), *xla_args, check=False,
    )
    assert rc != 0

    # PEP 440 normalization: local `+` tags and Cargo prereleases succeed; invalid fails.
    rc_badv, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_ver"),
        "--prebuilt-ext", str(ext_path), *xla_args, "--version", "0.1.0-bad-ver", check=False,
    )
    assert rc_badv != 0
    for raw_v, norm_v in (("0.1.0+cu13", "0.1.0+cu13"), ("0.2.0-rc.1+cu13", "0.2.0rc1+cu13")):
        _, w_v, _ = _run_release(
            "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / f"v_{norm_v}"),
            "--prebuilt-ext", str(ext_path), *xla_args, "--version", raw_v,
        )
        whl_v = Path(w_v["wheel"])
        assert len(whl_v.stem.split("-")) == 5 and whl_v.name.startswith(f"rime-{norm_v}-cp312-abi3-")
        unp = tmp_path / f"site_{norm_v}"
        with zipfile.ZipFile(whl_v, "r") as zf:
            assert f"rime-{norm_v}.dist-info/METADATA" in zf.namelist()
            zf.extractall(unp)
        probe_ver = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            f"import rime; assert rime.__version__ == {norm_v!r}"
        )
        subprocess.run([sys.executable, "-I", "-S", "-c", probe_ver, str(unp)], check=True)

    # Cross-platform target suffix + PE/Mach-O export & minos checks (valid even on Linux hosts).
    good_pe = tmp_path / "good.pyd"
    good_pe.write_bytes(_build_synthetic_pe_dll(export_name=b"PyInit__rime"))
    _, w_pe, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "win_ok"),
        "--prebuilt-ext", str(good_pe), "--platform-tag", "win_amd64",
    )
    with zipfile.ZipFile(Path(w_pe["wheel"]), "r") as zf:
        assert "rime/_rime.pyd" in zf.namelist() and "rime/_rime.abi3.so" not in zf.namelist()
    bad_pe = tmp_path / "bad.pyd"
    bad_pe.write_bytes(_build_synthetic_pe_dll(export_name=b"unrelated_export"))
    rc_pe, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "win_bad"),
        "--prebuilt-ext", str(bad_pe), "--platform-tag", "win_amd64", check=False,
    )
    assert rc_pe != 0
    # `--glibc` combined with a non-manylinux platform tag must fail closed.
    rc_win_glibc, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "win_glibc"),
        "--prebuilt-ext", str(good_pe), "--platform-tag", "win_amd64", "--glibc", "2.28", check=False,
    )
    assert rc_win_glibc != 0

    # macOS >= 11 pip tags require minor 0: binary with minos 14.4 must reject both `macosx_14_4`
    # (non-zero minor) and `macosx_14_0` (understates floor), while accepting `macosx_15_0`.
    good_macho = tmp_path / "good_mac.so"
    good_macho.write_bytes(
        _build_synthetic_macho(filetype=6, minos=(14, 4), text_syms=(b"_PyInit__rime",))
    )
    _, w_mac, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "mac_ok"),
        "--prebuilt-ext", str(good_macho), "--platform-tag", "macosx_15_0_arm64",
    )
    with zipfile.ZipFile(Path(w_mac["wheel"]), "r") as zf:
        assert "rime/_rime.abi3.so" in zf.namelist()
    for bad_mac_tag in ("macosx_14_4_arm64", "macosx_14_0_arm64"):
        rc_minos, _, _ = _run_release(
            "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / f"mac_{bad_mac_tag}"),
            "--prebuilt-ext", str(good_macho), "--platform-tag", bad_mac_tag, check=False,
        )
        assert rc_minos != 0
    rc_mac_glibc, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "mac_glibc"),
        "--prebuilt-ext", str(good_macho), "--platform-tag", "macosx_15_0_arm64", "--glibc", "2.28",
        check=False,
    )
    assert rc_mac_glibc != 0
    for label, payload in (
        ("other", _build_synthetic_macho(filetype=6, minos=(14, 0), text_syms=(b"_other_sym",))),
        ("data", _build_synthetic_macho(filetype=6, minos=(14, 0), data_syms=(b"_PyInit__rime",))),
    ):
        bad_macho = tmp_path / f"bad_mac_{label}.so"
        bad_macho.write_bytes(payload)
        rc_msym, _, _ = _run_release(
            "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / f"mac_sym_{label}"),
            "--prebuilt-ext", str(bad_macho), "--platform-tag", "macosx_14_0_arm64", check=False,
        )
        assert rc_msym != 0

    # Pure-Python `.a` verifier must require real callable text/function exports on BOTH Mach-O
    # and ELF64 archives, accept empty symbol-less Rust CGUs, and reject data-section symbols.
    mac_syms = tuple(f"_{s}".encode("ascii") for s in _C_ABI_SYMBOLS)
    good_mac_ar = tmp_path / "good_mac.a"
    good_mac_ar.write_bytes(
        b"!<arch>\n"
        + _build_ar_member("empty_cgu.rcgu.o", _build_synthetic_macho(filetype=1))
        + _build_ar_member(
            "rime_xla_long_name.rcgu.o",
            _build_synthetic_macho(filetype=1, text_syms=mac_syms),
        )
    )
    _, a_mac, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "mac_ar_ok"),
        "--prebuilt-lib", str(good_mac_ar), "--target-triple", "aarch64-apple-darwin",
    )
    assert Path(a_mac["archive"]).is_file()
    for label, ar_bytes in (
        (
            "missing",
            b"!<arch>\n" + _build_ar_member("p.o", _build_synthetic_macho(filetype=1, text_syms=mac_syms[:1])),
        ),
        (
            "data_def",
            b"!<arch>\n"
            + _build_ar_member(
                "data.o",
                _build_synthetic_macho(filetype=1, text_syms=mac_syms[1:], data_syms=mac_syms[:1]),
            ),
        ),
    ):
        bad_ar = tmp_path / f"bad_mac_{label}.a"
        bad_ar.write_bytes(ar_bytes)
        rc_mar, _, _ = _run_release(
            "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / f"mac_ar_{label}"),
            "--prebuilt-lib", str(bad_ar), "--target-triple", "aarch64-apple-darwin", check=False,
        )
        assert rc_mar != 0

    elf_names = tuple(s.encode("ascii") for s in _C_ABI_SYMBOLS)
    good_elf_ar = tmp_path / "good_elf.a"
    good_elf_ar.write_bytes(
        b"!<arch>\n"
        + _build_ar_member("empty.o", _build_synthetic_elf64_obj())
        + _build_ar_member(
            "abi.o",
            _build_synthetic_elf64_obj(syms=tuple((n, 2, 1) for n in elf_names)),
        )
    )
    good_elf_so = tmp_path / "good_elf_x86_64.so"
    good_elf_so.write_bytes(_build_synthetic_elf64_cdylib(e_machine=62))
    # Linux xla-archive with `--prebuilt-lib` MUST require `--prebuilt-xla-lib` (never silently omit).
    rc_missing_so, _, err_missing_so = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "elf_ar_no_so"),
        "--prebuilt-lib", str(good_elf_ar), "--target-triple", "x86_64-unknown-linux-gnu",
        check=False,
    )
    assert rc_missing_so != 0 and "requires --prebuilt-xla-lib" in err_missing_so
    _, a_elf, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "elf_ar_ok"),
        "--prebuilt-lib", str(good_elf_ar), "--prebuilt-xla-lib", str(good_elf_so),
        "--target-triple", "x86_64-unknown-linux-gnu",
    )
    assert Path(a_elf["archive"]).is_file()
    for label, bad_syms in (
        ("data_obj", ((elf_names[0], 1, 2), *((n, 2, 1) for n in elf_names[1:]))),
        ("nonexec_func", ((elf_names[0], 2, 2), *((n, 2, 1) for n in elf_names[1:]))),
    ):
        bad_elf_ar = tmp_path / f"bad_elf_{label}.a"
        bad_elf_ar.write_bytes(
            b"!<arch>\n" + _build_ar_member("abi.o", _build_synthetic_elf64_obj(syms=bad_syms))
        )
        rc_ear, _, _ = _run_release(
            "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / f"elf_ar_{label}"),
            "--prebuilt-lib", str(bad_elf_ar), "--prebuilt-xla-lib", str(good_elf_so),
            "--target-triple", "x86_64-unknown-linux-gnu", check=False,
        )
        assert rc_ear != 0


def _assert_linux_manylinux_auditwheel_policies(ext_path: Path, tmp_path: Path) -> None:
    if sys.platform != "linux":
        return
    xla_args = _host_xla_cdylib_args(tmp_path)
    rc_no_xla, _, err_no_xla = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "missing_xla_so"),
        "--prebuilt-ext", str(ext_path), check=False,
    )
    assert rc_no_xla != 0 and "requires --prebuilt-xla-lib" in err_no_xla
    arch = "x86_64" if platform.machine().lower() in ("x86_64", "amd64") else "aarch64"
    wrong_arch = "linux_aarch64" if arch == "x86_64" else "linux_x86_64"
    rc_arch, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_arch"),
        "--prebuilt-ext", str(ext_path), *xla_args, "--platform-tag", wrong_arch, check=False,
    )
    assert rc_arch != 0

    # True absence test: block both PATH `auditwheel` AND `import auditwheel` (via empty site/PATH)
    # and assert the explicit fail-closed missing-auditwheel error message.
    no_aw_site = tmp_path / "no_aw_site"
    no_aw_site.mkdir()
    (no_aw_site / "sitecustomize.py").write_text(
        "import importlib.util\n"
        "_orig = importlib.util.find_spec\n"
        "importlib.util.find_spec = lambda name, *a, **kw: None "
        "if name == 'auditwheel' or name.startswith('auditwheel.') else _orig(name, *a, **kw)\n",
        encoding="utf-8",
    )
    no_aw_out = tmp_path / "no_auditwheel"
    rc_no_aw, _, err_no_aw = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(no_aw_out),
        "--prebuilt-ext", str(ext_path), *xla_args, "--glibc", "2.28", check=False,
        env={**os.environ, "PATH": "", "PYTHONPATH": str(no_aw_site)},
    )
    assert rc_no_aw != 0 and "requires auditwheel" in err_no_aw and not list(no_aw_out.glob("*.whl"))

    # Installed-package (`python -m auditwheel show --json`) fallback with PATH="" verifies the
    # module invocation path directly on both a 1-step near-boundary rejection and acceptance.
    pkg_aw = tmp_path / "pkg_aw_site"
    (pkg_aw / "auditwheel").mkdir(parents=True)
    (pkg_aw / "auditwheel" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_aw / "auditwheel" / "__main__.py").write_text(
        "import json, sys\n"
        "assert sys.argv[1:3] == ['show', '--json'] and sys.argv[3].endswith('.whl')\n"
        f"print(json.dumps({{'overall_tag': 'manylinux_2_28_{arch}', "
        f"'sym_tag': 'manylinux_2_28_{arch}'}}))\n",
        encoding="utf-8",
    )
    pkg_env = {**os.environ, "PATH": "", "PYTHONPATH": str(pkg_aw)}
    rc_pkg_bad, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "pkg_aw_bad"),
        "--prebuilt-ext", str(ext_path), *xla_args, "--glibc", "2.17", check=False, env=pkg_env,
    )
    assert rc_pkg_bad != 0 and not list((tmp_path / "pkg_aw_bad").glob("*.whl"))
    rc_pkg_ok, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "pkg_aw_ok"),
        "--prebuilt-ext", str(ext_path), *xla_args, "--glibc", "2.28", check=False, env=pkg_env,
    )
    assert rc_pkg_ok == 0 and len(list((tmp_path / "pkg_aw_ok").glob("*.whl"))) == 1

    # CLI `auditwheel show --json` near-boundary matrix (2_28 vs 2_17, 2_35 vs 2_34, linux vs 2_39).
    for overall, claim, expect_ok in (
        (f"manylinux_2_28_{arch}", "2.17", False),
        (f"manylinux_2_35_{arch}", "2.34", False),
        (f"linux_{arch}", "2.39", False),
        (f"manylinux_2_28_{arch}", "2.28", True),
        (f"manylinux_2_28_{arch}", "2.31", True),
    ):
        shim_dir = tmp_path / f"aw_{overall}_{claim}"
        shim_dir.mkdir()
        aw_shim = shim_dir / "auditwheel"
        aw_shim.write_text(
            f'#!/bin/sh\nprintf \'{{"overall_tag": "{overall}", "sym_tag": "{overall}"}}\\n\'\n',
            encoding="utf-8",
        )
        aw_shim.chmod(0o755)
        out_dir = tmp_path / f"aw_out_{overall}_{claim}"
        rc_aw, _, _ = _run_release(
            "wheel", "--repo-root", str(ROOT), "--out-dir", str(out_dir),
            "--prebuilt-ext", str(ext_path), *xla_args, "--glibc", claim,
            check=False, env={**os.environ, "PATH": f"{shim_dir}:{os.environ.get('PATH', '')}"},
        )
        if expect_ok:
            assert rc_aw == 0 and len(list(out_dir.glob("*.whl"))) == 1
        else:
            assert rc_aw != 0 and not list(out_dir.glob("*.whl"))


def test_standalone_rime_wheel_is_deterministic_pep427_valid_and_imports_without_dew(
    tmp_path: Path,
) -> None:
    """Packs live `_rime` through `release.py wheel`, checks complete PEP 427 RECORD integrity,
    package-relative `rime/__init__.pyi` stubs, Apache-2.0 + HiGHS MIT Metadata 2.4 licenses,
    `-I -S` zero-Dew isolation & pickle round-trips, real two-binary coexistence & pickling,
    PEP 440 local/prerelease normalization, cross-format PE/Mach-O validation, and auditwheel
    near-boundary manylinux policy enforcement."""
    ext_path = _live_extension_path(tmp_path)
    xla_args = _host_xla_cdylib_args(tmp_path)

    _, w1, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "w1"),
        "--prebuilt-ext", str(ext_path), *xla_args,
    )
    _, w2, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "w2"),
        "--prebuilt-ext", str(ext_path), *xla_args,
    )
    wheel1, wheel2 = Path(w1["wheel"]), Path(w2["wheel"])
    assert wheel1.name == wheel2.name and w1["sha256"] == w2["sha256"]
    assert wheel1.read_bytes() == wheel2.read_bytes()
    assert (wheel1.parent / f"{wheel1.name}.sha256").read_text(encoding="utf-8").startswith(w1["sha256"])

    ext_arcname = "rime/_rime.pyd" if sys.platform == "win32" else "rime/_rime.abi3.so"
    dist_info = f"rime-{_workspace_version()}.dist-info"
    with zipfile.ZipFile(wheel1, "r") as zf:
        names = set(zf.namelist())
        assert {
            ext_arcname,
            "rime/__init__.py",
            "rime/__init__.pyi",
            "rime/_rime.pyi",
            "rime/py.typed",
            f"{dist_info}/METADATA",
            f"{dist_info}/WHEEL",
            f"{dist_info}/RECORD",
            f"{dist_info}/licenses/LICENSE",
            f"{dist_info}/licenses/highs-LICENSE",
        }.issubset(names)
        init_pyi = zf.read("rime/__init__.pyi").decode("utf-8")
        ast.parse(init_pyi)
        assert "from ._rime import (" in init_pyi and "import _rime" not in init_pyi
        for sym in ("TargetHandle", "facts_catalog_targets", "codegen_emit_stage4_gemm_ptx", "LAUNCH_ABI_VERSION"):
            assert f"{sym} as {sym}" in init_pyi
        for type_only in ("PtxasProbe", "MeasuredLike", "ClockedDict", "EquivalenceStatus"):
            assert type_only not in init_pyi
            assert type_only in zf.read("rime/_rime.pyi").decode("utf-8")
        meta_bytes = zf.read(f"{dist_info}/METADATA")
        assert meta_bytes == (wheel1.parent / f"{wheel1.name}.metadata").read_bytes()
        meta_text = meta_bytes.decode("utf-8")
        assert "License-Expression: Apache-2.0 AND MIT" in meta_text
        assert "License-File: LICENSE" in meta_text and "License-File: highs-LICENSE" in meta_text
        assert "Apache License" in zf.read(f"{dist_info}/licenses/LICENSE").decode("utf-8")
        assert "Root-Is-Purelib: false" in zf.read(f"{dist_info}/WHEEL").decode("utf-8")
        _verify_complete_wheel_record(zf, dist_info)

    _assert_wheel_isolated_and_coexistence_pickle(wheel1, ext_path, tmp_path)
    _assert_cross_format_and_version_validation(ext_path, tmp_path)
    _assert_linux_manylinux_auditwheel_policies(ext_path, tmp_path)


def _build_bad_abi_stub_archive(scratch: Path) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    ar = shutil.which("ar")
    assert cc is not None and ar is not None
    stub_c = scratch / "stub.c"
    stub_o = scratch / "stub.o"
    stub_a = scratch / "librime_xla_bad.a"
    stub_lines = [
        "#include <stddef.h>\n",
        "#include <stdint.h>\n",
        "uint32_t rime_xla_abi_version(void) { return 999999u; }\n",
    ]
    for sym in _C_ABI_SYMBOLS:
        if sym != "rime_xla_abi_version":
            stub_lines.append(f"void {sym}(void) {{}}\n")
    stub_c.write_text("".join(stub_lines), encoding="utf-8")
    subprocess.run([cc, "-c", str(stub_c), "-o", str(stub_o)], check=True)
    subprocess.run([ar, "rcs", str(stub_a), str(stub_o)], check=True)
    return stub_a


def test_rime_xla_bzlmod_archive_packages_and_links_cleanly(tmp_path: Path) -> None:
    """Builds the `@rime_xla` Bzlmod tarball via Cargo `--target`, verifies Apache-2.0 LICENSE,
    exported C ABI symbols, C++17 `--smoke-link` execution, SHA-256/SRI determinism, wrong-arch
    rejection, and atomic preservation of existing outputs when `--smoke-link` fails."""
    if sys.platform == "win32":
        rc_win, _, err_win = _run_release(
            "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "a1"), check=False
        )
        assert rc_win != 0 and "targets Unix staticlibs" in err_win
        return
    _, a1, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "a1"), "--smoke-link"
    )
    arch1 = Path(a1["archive"])
    extract1 = tmp_path / "extract1"
    with tarfile.open(arch1, "r:gz") as tf:
        members = {m.name.split("/", 1)[1] for m in tf.getmembers() if "/" in m.name}
        tf.extractall(extract1, filter="data")
    assert {
        "MODULE.bazel",
        "BUILD.bazel",
        "include/rime_xla.h",
        "include/rime_xla_wire.hpp",
        "lib/librime_xla.a",
        "LICENSE",
    }.issubset(members)
    if sys.platform == "linux":
        assert "lib/librime_xla.so" in members
    lic_files = list(extract1.glob("*/LICENSE"))
    assert len(lic_files) == 1 and "Apache License" in lic_files[0].read_text(encoding="utf-8")

    lib_paths = list(extract1.glob("*/lib/librime_xla.a"))
    assert len(lib_paths) == 1
    so_paths = list(extract1.glob("*/lib/librime_xla.so"))
    extra_xla_args = ["--prebuilt-xla-lib", str(so_paths[0])] if sys.platform == "linux" else []
    if sys.platform == "linux":
        assert len(so_paths) == 1
        # Verify wheel bundling of `rime/librime_xla.so` accepts the verified cdylib and rejects
        # an extension binary whose SONAME and exports do not match `librime_xla.so`.
        ext_live = _live_extension_path(tmp_path)
        _, w_xla, _ = _run_release(
            "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "w_xla"),
            "--prebuilt-ext", str(ext_live), "--prebuilt-xla-lib", str(so_paths[0]),
        )
        with zipfile.ZipFile(Path(w_xla["wheel"]), "r") as zf:
            assert "rime/librime_xla.so" in zf.namelist()
        rc_bad_xla, _, _ = _run_release(
            "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "w_bad_xla"),
            "--prebuilt-ext", str(ext_live), "--prebuilt-xla-lib", str(ext_live), check=False,
        )
        assert rc_bad_xla != 0
    _, a2, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "a2"),
        "--prebuilt-lib", str(lib_paths[0]), *extra_xla_args,
    )
    arch2 = Path(a2["archive"])
    assert arch1.name == arch2.name and a1["sha256"] == a2["sha256"] and a1["sri"] == a2["sri"]
    assert arch1.read_bytes() == arch2.read_bytes()
    raw_sha = hashlib.sha256(arch1.read_bytes()).digest()
    assert a1["sri"] == "sha256-" + base64.b64encode(raw_sha).decode("ascii")

    wrong_triple = (
        "aarch64-unknown-linux-gnu"
        if platform.machine().lower() in ("x86_64", "amd64")
        else "x86_64-unknown-linux-gnu"
    )
    rc_arch, _, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_arch"),
        "--prebuilt-lib", str(lib_paths[0]), "--target-triple", wrong_triple, check=False,
    )
    assert rc_arch != 0
    rc_cross, _, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_cross"),
        "--target-triple", wrong_triple, "--smoke-link", check=False,
    )
    assert rc_cross != 0

    bad_stub = _build_bad_abi_stub_archive(tmp_path)
    orig_arch = arch1.read_bytes()
    orig_sha = (arch1.parent / f"{arch1.name}.sha256").read_bytes()
    orig_sri = (arch1.parent / f"{arch1.name}.sri").read_bytes()
    rc_bad, _, _ = _run_release(
        "xla-archive", "--repo-root", str(ROOT), "--out-dir", str(arch1.parent),
        "--prebuilt-lib", str(bad_stub), *extra_xla_args, "--smoke-link", check=False,
    )
    assert rc_bad != 0
    assert arch1.read_bytes() == orig_arch
    assert (arch1.parent / f"{arch1.name}.sha256").read_bytes() == orig_sha
    assert (arch1.parent / f"{arch1.name}.sri").read_bytes() == orig_sri
    assert not list(arch1.parent.glob("*.tmp"))


def _run_export(*args: str, check: bool = True) -> tuple[int, dict[str, str]]:
    res = subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"export_standalone.py {' '.join(args)} failed (exit {res.returncode}):\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    kv = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
    return res.returncode, kv


def _fresh_rust_home_without_prebuilt(
    tmp_path: Path, cold_target_override: Path | None = None
) -> tuple[dict[str, str], Path, Path]:
    """Builds an env with a private `HOME`, private `DEW_RUST_HOME`, and private Cargo `target/`
    (NO `kept/` prebuilt extension, NO `$HOME/.cache/dew/rust-artifacts`, NO `DEW_RUST_KEPT`),
    reusing ONLY the read-only `rustup`/`cargo` toolchain+registry and a copied HiGHS source
    tarball so Cargo MUST perform a true cold compile of `dest/rust/crates/rime-py`."""
    orig_home = Path(os.environ.get("DEW_RUST_HOME") or (Path.home() / ".cache" / "dew" / "rust"))
    isolated_home = tmp_path / "ih"
    isolated_home.mkdir()
    fresh_home = isolated_home / "r"
    fresh_home.mkdir(parents=True)
    cold_target = cold_target_override if cold_target_override is not None else (fresh_home / "target")
    if sys.platform == "linux":
        for sub in ("rustup", "cargo"):
            src_sub = orig_home / sub
            if src_sub.exists():
                (fresh_home / sub).symlink_to(src_sub, target_is_directory=True)
    fresh_highs = fresh_home / "highs"
    fresh_highs.mkdir()
    cand_roots = [orig_home]
    if os.environ.get("DEW_RUST_KEPT"):
        cand_roots.append(Path(os.environ["DEW_RUST_KEPT"]))
    for cand_root in cand_roots:
        cand_highs = cand_root / "highs"
        if cand_highs.is_dir():
            for arc in cand_highs.glob("highs-*.tar.gz"):
                if arc.is_file() and not (fresh_highs / arc.name).exists():
                    shutil.copyfile(arc, fresh_highs / arc.name)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "DEW_RUST_KEPT",
            "DEW_RUST_PREBUILT",
            "DEW_RUST_ARTIFACTS",
            "DEW_RUST_DESTINATION",
            "CARGO_TARGET_DIR",
        )
    }
    if sys.platform != "linux":
        env.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
        env.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
        env["CARGO_TARGET_DIR"] = str(cold_target)
    env["HOME"] = str(isolated_home)
    env["DEW_RUST_HOME"] = str(fresh_home)
    return env, fresh_home, cold_target


def _assert_export_preserves_git_hardlinks_and_mode_digest(
    exported: Path, tmp_path: Path, initial_digest: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Both normal `.git/` directory and `.git` worktree file survive default export with NO
    # `--preserve-extra .git`, hardlinked destination files are never mutated in place, a
    # directory occupying a newly required file is replaced cleanly, and bidirectional preserve
    # conflicts (`--preserve-extra README.md/notes`) are rejected before modifying `dest`.
    wt_dest = tmp_path / "wt-standalone"
    wt_dest.mkdir()
    (wt_dest / ".git").write_text("gitdir: /nonexistent/worktree/gitdir\n", encoding="utf-8")
    (wt_dest / "README.md").mkdir()
    (wt_dest / "README.md" / "notes").write_text("keep-me\n", encoding="utf-8")
    rc_conf, _ = _run_export(
        "--source-root", str(ROOT), "--dest", str(wt_dest),
        "--preserve-extra", "README.md/notes", check=False,
    )
    assert rc_conf != 0 and (wt_dest / "README.md" / "notes").read_text(encoding="utf-8") == "keep-me\n"

    hardlink_peer = tmp_path / "hardlink-peer.txt"
    hardlink_peer.write_text("original-peer-bytes\n", encoding="utf-8")
    (wt_dest / "LICENSE").hardlink_to(hardlink_peer)
    _, wt_kv = _run_export("--source-root", str(ROOT), "--dest", str(wt_dest))
    assert (wt_dest / ".git").is_file() and "gitdir:" in (wt_dest / ".git").read_text(encoding="utf-8")
    assert (wt_dest / "README.md").is_file()
    assert hardlink_peer.read_text(encoding="utf-8") == "original-peer-bytes\n"
    assert "Apache License" in (wt_dest / "LICENSE").read_text(encoding="utf-8")
    assert wt_kv["digest"] == initial_digest

    # 2. Non-Git source export excludes `rust/dist/*.whl`, hashes normalized executable modes,
    # rejects missing required subtrees (`rust/spock`), rejects symlinked source ancestors, and
    # aborts fail-closed on traversal `OSError` (deterministic even under root).
    non_git_src = tmp_path / "non-git-src"
    shutil.copytree(exported, non_git_src, ignore=shutil.ignore_patterns(".git", "site"))
    (non_git_src / "rust" / "dist").mkdir()
    (non_git_src / "rust" / "dist" / "stray.whl").write_bytes(b"stray")
    out_a, out_b = tmp_path / "ng-a", tmp_path / "ng-b"
    _, kv_a = _run_export("--source-root", str(non_git_src), "--dest", str(out_a))
    assert not (out_a / "rust" / "dist").exists()
    if os.name == "posix":
        tool_sh = non_git_src / "tools" / "miri.sh"
        tool_sh.chmod(0o644)
        _, kv_b = _run_export("--source-root", str(non_git_src), "--dest", str(out_b))
        assert kv_a["digest"] != kv_b["digest"]
        tool_sh.chmod(0o755)

    # Symlinked source ancestor (`rust/crates/rime-py/src -> sibling`) must be rejected.
    sibling_src = tmp_path / "sibling-rime-py-src"
    py_src = non_git_src / "rust" / "crates" / "rime-py" / "src"
    shutil.move(str(py_src), str(sibling_src))
    py_src.symlink_to(sibling_src, target_is_directory=True)
    rc_sym, _ = _run_export("--source-root", str(non_git_src), "--dest", str(out_a), check=False)
    assert rc_sym != 0
    py_src.unlink()
    shutil.move(str(sibling_src), str(py_src))

    # Missing required non-Git subtree (`rust/spock`) must fail closed without pruning `out_a`.
    spock_bak = tmp_path / "spock-bak"
    shutil.move(str(non_git_src / "rust" / "spock"), str(spock_bak))
    rc_spock, _ = _run_export("--source-root", str(non_git_src), "--dest", str(out_a), check=False)
    assert rc_spock != 0 and (out_a / "rust" / "spock").is_dir()
    shutil.move(str(spock_bak), str(non_git_src / "rust" / "spock"))

    # Deterministic traversal error injection (works identically under root and non-root).
    import pytest

    spec = importlib.util.spec_from_file_location("rime_export_mod", EXPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    exp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp_mod)
    orig_walk = os.walk

    def failing_walk(
        top: str | os.PathLike[str],
        topdown: bool = True,
        onerror: Callable[[OSError], object] | None = None,
        followlinks: bool = False,
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        if Path(top) == non_git_src / "rust" / "crates" and onerror is not None:
            onerror(PermissionError(errno.EACCES, "injected EACCES", str(py_src)))
        return orig_walk(top, topdown=topdown, onerror=onerror, followlinks=followlinks)

    with monkeypatch.context() as mp:
        mp.setattr(os, "walk", failing_walk)
        with pytest.raises(PermissionError):
            exp_mod.export_standalone(non_git_src, out_a)
    assert (out_a / "rust" / "crates" / "rime-py" / "src" / "lib.rs").is_file()


def test_standalone_rime_repo_export_is_self_contained_and_packages_both_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exports a standalone `AshishKumar4/rime` tree via `export_standalone.py`, verifies automatic
    `.git` preservation (normal repo & worktree), scoped pruning, hardlink/symlink/overlap/preserve
    safety, mode-sensitive digest, fail-closed traversal & missing-subtree checks, standalone test
    import without top-level `_rime`, and a true cold wheel build from `dest` (private `HOME` and
    private Cargo `target/`) plus `@rime_xla` `--smoke-link`."""
    dest = tmp_path / "standalone-rime"
    (dest / ".git").mkdir(parents=True)
    (dest / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (dest / "site").mkdir(parents=True)
    (dest / "site" / "index.html").write_text("<html>rime</html>\n", encoding="utf-8")
    (dest / "tools").mkdir(parents=True)
    (dest / "tools" / "obsolete_dew_only.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    outside_dir = tmp_path / "outside-target"
    outside_dir.mkdir()
    (dest / "docs").symlink_to(outside_dir, target_is_directory=True)

    _, kv = _run_export("--source-root", str(ROOT), "--dest", str(dest))
    assert int(kv["written"]) > 0 and int(kv["pruned"]) == 1 and len(kv["digest"]) == 64
    assert (dest / ".git" / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/main\n"
    assert (dest / "site" / "index.html").read_text(encoding="utf-8") == "<html>rime</html>\n"
    assert not (dest / "docs").is_symlink() and list(outside_dir.iterdir()) == []
    assert (dest / "docs" / "assets" / "banner-light.svg").is_file()
    assert (dest / "docs" / "assets" / "banner-dark.svg").is_file()
    assert not (dest / "tools" / "obsolete_dew_only.sh").exists() and not (dest / "src" / "dew").exists()

    rc_overlap, _ = _run_export("--source-root", str(dest), "--dest", str(dest / "nested"), check=False)
    assert rc_overlap != 0
    _, kv2 = _run_export("--source-root", str(ROOT), "--dest", str(dest))
    assert int(kv2["written"]) == 0 and int(kv2["pruned"]) == 0 and kv2["digest"] == kv["digest"]

    _assert_export_preserves_git_hardlinks_and_mode_digest(dest, tmp_path, kv["digest"], monkeypatch)

    # Exported test module itself must import cleanly with NO top-level `_rime` present.
    collect_probe = (
        "import importlib.util, sys; "
        "assert importlib.util.find_spec('_rime') is None; "
        "spec = importlib.util.spec_from_file_location('t_pkg', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)"
    )
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", collect_probe, str(dest / "tests" / "test_rime_packaging.py")],
        check=True,
    )

    # Build the standalone wheel directly from `dest` using a private `HOME` and private Cargo
    # `target/` (ZERO prebuilt cache reuse), confirming Cargo compiled `dest`'s own `rime-py`.
    # On Windows use a short temp root so HiGHS's nested CMake build paths stay under MAX_PATH.
    target_ctx = (
        tempfile.TemporaryDirectory(prefix="rt_")
        if sys.platform == "win32"
        else contextlib.nullcontext(None)
    )
    with target_ctx as short_cold_target:
        cold_override = Path(short_cold_target) if short_cold_target is not None else None
        build_env, fresh_home, cold_target = _fresh_rust_home_without_prebuilt(
            tmp_path, cold_target_override=cold_override
        )
        exported_release = dest / "rust" / "packaging" / "release.py"
        wheel_out_dir = tmp_path / "exp-wheel"
        w_res = subprocess.run(
            [
                sys.executable, str(exported_release), "wheel", "--repo-root", str(dest),
                "--out-dir", str(wheel_out_dir),
            ],
            capture_output=True, text=True, env=build_env, check=False,
        )
        assert w_res.returncode == 0, (
            f"exported wheel build failed (exit {w_res.returncode}):\n"
            f"stdout:\n{w_res.stdout}\nstderr:\n{w_res.stderr}"
        )
        if sys.platform == "linux":
            assert (fresh_home / "src" / "rust" / "crates" / "rime-py" / "src" / "lib.rs").is_file()
            assert (cold_target / "release" / "lib_rime.so").is_file()
        elif sys.platform == "darwin":
            assert (cold_target / "release" / "lib_rime.dylib").is_file()
        elif sys.platform == "win32":
            assert (cold_target / "release" / "_rime.dll").is_file()
        assert not list(wheel_out_dir.glob(".rime_ext_build_*"))
    w_kv = dict(line.split("=", 1) for line in w_res.stdout.splitlines() if "=" in line)
    built_wheel = Path(w_kv["wheel"])
    built_ext_dir = tmp_path / "built-ext"
    with zipfile.ZipFile(built_wheel, "r") as zf:
        assert {"rime/__init__.pyi", "rime/_rime.pyi"}.issubset(zf.namelist())
        zf.extractall(built_ext_dir)
    built_ext = built_ext_dir / "rime" / ("_rime.pyd" if sys.platform == "win32" else "_rime.abi3.so")
    _assert_wheel_isolated_and_coexistence_pickle(built_wheel, built_ext, tmp_path / "exp")

    if sys.platform != "win32":
        a_res = subprocess.run(
            [
                sys.executable, str(exported_release), "xla-archive", "--repo-root", str(dest),
                "--out-dir", str(tmp_path / "exp-xla"), "--smoke-link",
            ],
            capture_output=True, text=True, check=False,
        )
        assert a_res.returncode == 0, (
            f"exported xla-archive failed (exit {a_res.returncode}):\n"
            f"stdout:\n{a_res.stdout}\nstderr:\n{a_res.stderr}"
        )
        a_kv = dict(line.split("=", 1) for line in a_res.stdout.splitlines() if "=" in line)
        assert Path(a_kv["archive"]).is_file() and a_kv["sri"].startswith("sha256-")


def test_a_crates_digest_moves_with_what_its_library_is_built_of_and_with_nothing_else(tmp_path: Path) -> None:
    """The digest an extraction is kept by (`tools/rust_inputs.py crate-digest`) moves with the crate, a workspace crate
    it depends on or takes a file of, the lock, a file named beside them, the caller's compiler flags and Cargo's
    configuration; not with any other crate, nor with a test no library names."""
    def written(name: str, text: str) -> None:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    def digest(**flags: str) -> str:
        return subprocess.run([sys.executable, str(ROOT / "tools/rust_inputs.py"), "crate-digest", "top", "args"], cwd=tmp_path,
                              check=True, stdout=subprocess.PIPE, text=True, env={**os.environ, **flags}).stdout

    for name, needs in (("top", 'base = { path = "../base" }\nserde = "1"'), ("base", ""), ("other", ""), ("apart", "")):
        written(f"rust/crates/{name}/Cargo.toml", f'[package]\nname = "{name}"\n[dependencies]\n{needs}\n')
    moved = {"rust/crates/top/src/lib.rs": True, "rust/crates/base/src/lib.rs": True, "rust/Cargo.lock": True, "args": True,
             "rust/crates/other/src/shared.rs": True, "rust/crates/other/src/lib.rs": True, "rust/.cargo/config.toml": True,
             "rust/crates/top/tests/named.rs": True, "rust/crates/apart/src/lib.rs": False, "rust/crates/top/tests/t.rs": False}
    for name in moved:
        written(name, "first")
    written("rust/crates/top/src/taken.rs", '#[path = "../../other/src/shared.rs"]\nmod shared;\n'
            'include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/named.rs"));\n')
    for name, moves in moved.items():
        before = digest()
        written(name, "second")
        assert (digest() != before) == moves, name
    assert digest(RUSTFLAGS="-Copt-level=1") != digest() == digest(CARGO_TERM_COLOR="never")


def test_a_version_bump_alone_moves_only_what_reads_the_version(tmp_path: Path) -> None:
    """`rime/parts.json`: bumping the workspace's version, where a release does (its manifest, locks and MODULE.bazel),
    moves the digests of what reads its version, and no other."""
    sys.path.insert(0, str(ROOT / "rust" / "packaging"))
    import parts

    copied = tmp_path / "repo"
    for rel in ("rust-toolchain.toml", "src/_rime.pyi", "rust/Cargo.toml", "rust/Cargo.lock", "rust/packaging/rime/__init__.py"):
        (copied / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, copied / rel)
    shutil.copytree(ROOT / "rust" / "crates", copied / "rust" / "crates", ignore=shutil.ignore_patterns("target"))
    before = parts.table(copied, library=True)
    manifest = copied / "rust" / "Cargo.toml"
    manifest_text = manifest.read_text(encoding="utf-8")
    version = re.search(r'^\[workspace\.package\][^\[]*?^version = "([^"]+)"', manifest_text, re.M | re.S).group(1)
    quoted = re.escape(version)
    manifest_bumped = re.sub(
        rf'(^\[workspace\.package\][^\[]*?^version\s*=\s*)"{quoted}"', r'\1"99.0.0"', manifest_text, count=1, flags=re.M | re.S
    )
    assert manifest_bumped != manifest_text
    manifest.write_text(manifest_bumped, encoding="utf-8")
    module = copied / "rust" / "crates" / "rime-xla" / "bzlmod" / "MODULE.bazel"
    module_text = module.read_text(encoding="utf-8")
    module_bumped = re.sub(rf'(\bversion\s*=\s*)"{quoted}"', r'\1"99.0.0"', module_text, count=1)
    assert module_bumped != module_text
    module.write_text(module_bumped, encoding="utf-8")
    members = "|".join(re.escape(member) for member in sorted(parts._Sources(copied).members))
    member_lock_re = re.compile(rf'(name = "(?:{members})"\r?\nversion = )"{quoted}"')
    for lock in (copied / "rust").rglob("Cargo.lock"):
        lock_text = lock.read_text(encoding="utf-8")
        lock_bumped = member_lock_re.sub(r'\1"99.0.0"', lock_text)
        assert lock_bumped != lock_text, lock
        lock.write_text(lock_bumped, encoding="utf-8")
    after = parts.table(copied, library=True)
    moved = {name for name, digest in before["names"].items() if after["names"][name] != digest}
    assert set(after["names"]) == set(before["names"])
    assert "RIME_CORE_VERSION" in moved
    assert "ResidualCalibrator" not in moved and after["files"] == before["files"], sorted(moved)


def test_a_change_behind_a_name_moves_its_digest(tmp_path: Path) -> None:
    """`rime/parts.json`: a change to what a name's file imports through `crate::`, moves that name's digest, and not
    the library's, which reaches none of it."""
    sys.path.insert(0, str(ROOT / "rust" / "packaging"))
    import parts

    copied = tmp_path / "repo"
    for rel in ("rust-toolchain.toml", "src/_rime.pyi", "rust/Cargo.toml", "rust/Cargo.lock", "rust/packaging/rime/__init__.py"):
        (copied / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, copied / rel)
    shutil.copytree(ROOT / "rust" / "crates", copied / "rust" / "crates", ignore=shutil.ignore_patterns("target"))
    before = parts.table(copied, library=True)
    root = copied / "rust" / "crates" / "rime-py" / "src" / "digests.rs"
    # derive_config_key parses its hashes by parse_hash32, which canon_py.rs takes from `crate::digests`.
    text = root.read_text(encoding="utf-8")
    assert "fn parse_hash32(hex: &str)" in text
    root.write_text(text.replace("fn parse_hash32(hex: &str)", "fn parse_hash32(hex: &str) /* another */", 1), encoding="utf-8")
    after = parts.table(copied, library=True)
    assert after["names"]["derive_config_key"] != before["names"]["derive_config_key"]
    assert after["files"] == before["files"]

