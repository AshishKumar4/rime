"""Behavioral CLI tests for the standalone Rime wheel's packaging."""

from __future__ import annotations

import ast
import base64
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
import tomllib
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE_SCRIPT = ROOT / "rust" / "packaging" / "release.py"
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
    candidates = ["_rime"]
    if importlib.util.find_spec("rime") is not None:
        candidates.append("rime._rime")
    for mod_name in candidates:
        if importlib.util.find_spec(mod_name) is not None:
            mod = importlib.import_module(mod_name)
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
    ext_path = unp / "rime" / "_rime.abi3.so"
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
    pkg_dir = str(ROOT / "rust" / "packaging")
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    from release import normalize_wheel_version

    data = tomllib.loads((ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    version = data["workspace"]["package"]["version"]
    assert isinstance(version, str)
    return normalize_wheel_version(version)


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


def _build_synthetic_elf64_cdylib(
    *,
    e_machine: int = 62,
    soname: bytes = b"librime_xla.so",
    syms: tuple[bytes, ...] | None = None,
    needed: tuple[bytes, ...] = (),
) -> bytes:
    """Builds a minimal ELF64 `ET_DYN` shared object with `.text`, `.dynstr`, `.dynsym`, and
    `.dynamic` (`DT_SONAME` + optional `DT_NEEDED`), exercising cdylib validators across hosts."""
    if syms is None:
        syms = tuple(s.encode("ascii") for s in _C_ABI_SYMBOLS)
    dynstr = bytearray(b"\x00")
    soname_off = len(dynstr)
    dynstr.extend(soname + b"\x00")
    needed_offs: list[int] = []
    for dep in needed:
        needed_offs.append(len(dynstr))
        dynstr.extend(dep + b"\x00")
    dynsym = bytearray(24)  # null symbol 0
    for name in syms:
        name_off = len(dynstr)
        dynstr.extend(name + b"\x00")
        dynsym.extend(struct.pack("<IBBHQQ", name_off, (1 << 4) | 2, 0, 1, 0, 4))
    dynamic = bytearray()
    for dep_off in needed_offs:
        dynamic.extend(struct.pack("<qQ", 1, dep_off))  # DT_NEEDED
    dynamic.extend(struct.pack("<qQ", 14, soname_off))  # DT_SONAME
    dynamic.extend(struct.pack("<qQ", 0, 0))  # DT_NULL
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
    return ehdr + bytes(dynstr) + bytes(dynsym) + bytes(dynamic) + shdrs


def _host_xla_cdylib_args(tmp_path: Path) -> list[str]:
    e_machine = 62 if platform.machine().lower() in ("x86_64", "amd64") else 183
    xla_path = tmp_path / f"synth_librime_xla_{e_machine}.so"
    if not xla_path.is_file():
        xla_path.write_bytes(_build_synthetic_elf64_cdylib(e_machine=e_machine))
    cuda_path = tmp_path / f"synth_librime_pjrt_cuda_{e_machine}.so"
    if not cuda_path.is_file():
        cuda_path.write_bytes(
            _build_synthetic_elf64_cdylib(
                e_machine=e_machine,
                soname=b"librime_pjrt_cuda.so",
                syms=(b"GetPjrtApi",),
                needed=(b"libc.so.6", b"libdl.so.2"),
            )
        )
    return ["--prebuilt-xla-lib", str(xla_path), "--prebuilt-pjrt-cuda-lib", str(cuda_path)]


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
    top_ext = coexist / "_rime.abi3.so"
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


def _assert_versions_and_binaries_are_validated(ext_path: Path, tmp_path: Path) -> None:
    xla_args = _host_xla_cdylib_args(tmp_path)
    bogus = tmp_path / "bogus.so"
    bogus.write_bytes(b"not-an-elf")
    rc, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_ext"),
        "--prebuilt-ext", str(bogus), *xla_args, check=False,
    )
    assert rc != 0
    # An extension is no `librime_xla.so`: its SONAME and exports are not that library's.
    rc_xla, _, _ = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_xla"),
        "--prebuilt-ext", str(ext_path), "--prebuilt-xla-lib", str(ext_path),
        "--prebuilt-pjrt-cuda-lib", xla_args[3], check=False,
    )
    assert rc_xla != 0
    # A `librime_pjrt_cuda.so` carrying a hard DT_NEEDED on libcuda.so.1 must be rejected.
    e_machine = 62 if platform.machine().lower() in ("x86_64", "amd64") else 183
    bad_cuda = tmp_path / "bad_cuda_needed.so"
    bad_cuda.write_bytes(
        _build_synthetic_elf64_cdylib(
            e_machine=e_machine,
            soname=b"librime_pjrt_cuda.so",
            syms=(b"GetPjrtApi",),
            needed=(b"libc.so.6", b"libcuda.so.1"),
        )
    )
    rc_cuda_dep, _, err_cuda_dep = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "bad_cuda_dep"),
        "--prebuilt-ext", str(ext_path), "--prebuilt-xla-lib", xla_args[1],
        "--prebuilt-pjrt-cuda-lib", str(bad_cuda), check=False,
    )
    assert rc_cuda_dep != 0 and "DT_NEEDED" in err_cuda_dep
    rc_no_cuda, _, err_no_cuda = _run_release(
        "wheel", "--repo-root", str(ROOT), "--out-dir", str(tmp_path / "missing_cuda_so"),
        "--prebuilt-ext", str(ext_path), "--prebuilt-xla-lib", xla_args[1], check=False,
    )
    assert rc_no_cuda != 0 and "requires --prebuilt-pjrt-cuda-lib" in err_no_cuda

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


def _assert_linux_manylinux_auditwheel_policies(ext_path: Path, tmp_path: Path) -> None:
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
    PEP 440 local/prerelease normalization, rejected binaries, and auditwheel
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

    dist_info = f"rime-{_workspace_version()}.dist-info"
    with zipfile.ZipFile(wheel1, "r") as zf:
        names = set(zf.namelist())
        assert {
            "rime/_rime.abi3.so",
            "rime/librime_xla.so",
            "rime/librime_pjrt_cuda.so",
            "rime/_pjrt_cuda.py",
            "rime/__init__.py",
            "rime/__init__.pyi",
            "rime/_rime.pyi",
            "rime/py.typed",
            f"{dist_info}/METADATA",
            f"{dist_info}/WHEEL",
            f"{dist_info}/entry_points.txt",
            f"{dist_info}/RECORD",
            f"{dist_info}/licenses/LICENSE",
            f"{dist_info}/licenses/highs-LICENSE",
        }.issubset(names)
        assert zf.read(f"{dist_info}/entry_points.txt").decode("utf-8") == (
            "[jax_plugins]\nrime_cuda = rime._pjrt_cuda\n"
        )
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
    _assert_versions_and_binaries_are_validated(ext_path, tmp_path)
    _assert_linux_manylinux_auditwheel_policies(ext_path, tmp_path)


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
        written(f"rust/crates/{name}/Cargo.toml", f'[package]\nname = "{name}"\nversion.workspace = true\n[dependencies]\n{needs}\n')
    moved = {"rust/crates/top/src/lib.rs": True, "rust/crates/base/src/lib.rs": True, "rust/Cargo.lock": True, "args": True,
             "rust/crates/other/src/shared.rs": True, "rust/crates/other/src/lib.rs": True, "rust/.cargo/config.toml": True,
             "rust/crates/top/tests/named.rs": True, "rust/crates/apart/src/lib.rs": False, "rust/crates/top/tests/t.rs": False}
    for name in moved:
        written(name, "first")
    written("rust/Cargo.toml", '[workspace.package]\nversion = "1.0.0"\n')
    written("rust/crates/top/src/taken.rs", '#[path = "../../other/src/shared.rs"]\nmod shared;\n'
            'include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/named.rs"));\n')
    for name, moves in moved.items():
        before = digest()
        written(name, "second")
        assert (digest() != before) == moves, name
    assert len({digest(), digest(RUSTFLAGS="-Copt-level=1"), digest(MIRIFLAGS="-Zmiri-tree-borrows")}) == 3
    assert digest() == digest(CARGO_TERM_COLOR="never")
    # A release's bump, until a file of the build reads the version.
    for reads in (False, True):
        written("rust/crates/base/src/lib.rs", 'env!("CARGO_PKG_VERSION")' if reads else "")
        bumped = []
        for version in ("1.0.0", "1.0.1"):
            written("rust/Cargo.toml", f'[workspace.package]\nversion = "{version}"\n')
            written("rust/Cargo.lock", f'[[package]]\nname = "top"\nversion = "{version}"\n')
            bumped.append(digest())
        assert (bumped[0] != bumped[1]) == reads
    # A dependency's version is another's, and by chance the workspace's.
    pinned = []
    for version in ("1.0.1", "1.0.2"):
        written("rust/Cargo.toml", f'[workspace.package]\nversion = "1.0.1"\n\n[workspace.dependencies]\nserde = {{ version = "{version}" }}\n')
        pinned.append(digest())
    assert pinned[0] != pinned[1]


def test_a_locks_digest_moves_with_the_crates_it_downloads_and_not_with_a_release(tmp_path: Path) -> None:
    """The digest CI's toolchains are kept by (`tools/rust_inputs.py lock-digest`). A crate the workspace downloads, or
    holds with a version of its own, may have the workspace's by chance."""
    for name, version in (("own", ".workspace = true"), ("apart", ' = "1.0.0"')):
        (tmp_path / "rust/crates" / name).mkdir(parents=True)
        (tmp_path / "rust/crates" / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion{version}\n')

    def digest(own: str, apart: str = "1.0.0", serde: str = "1.0.0") -> str:
        (tmp_path / "rust/Cargo.toml").write_text(f'[workspace.package]\nedition = "2024"\nversion = "{own}"\n')
        entries = [("apart", apart, ""), ("own", own, ""), ("own", serde, 'source = "registry"\n'), ("serde", serde, 'source = "registry"\n')]
        (tmp_path / "rust/Cargo.lock").write_text(
            "\n".join(f'[[package]]\nname = "{name}"\nversion = "{version}"\n{source}' for name, version, source in entries))
        return subprocess.run([sys.executable, str(ROOT / "tools/rust_inputs.py"), "lock-digest", "rust/Cargo.lock"], cwd=tmp_path,
                              check=True, stdout=subprocess.PIPE, text=True).stdout

    assert digest("1.0.0") == digest("1.0.1")
    assert len({digest("1.0.0"), digest("1.0.0", apart="1.0.1"), digest("1.0.0", serde="1.0.1")}) == 3


def test_the_auditors_digest_moves_with_an_audit_and_not_with_an_emitter(tmp_path: Path) -> None:
    """The digest a run's audits are kept by (`tools/rust_inputs.py auditor-digest`) moves with each module that
    `cfg(rime_auditor)` builds and each crate it depends on, not with a module that cfg leaves out."""
    codegen = "rust/crates/rime-ptx/src/codegen"
    moved = {f"{codegen}/protocol.rs": True, f"{codegen}/machine/mod.rs": True, "rust/crates/facts/src/lib.rs": True,
             f"{codegen}/rows/norm.rs": False, f"{codegen}/certify.rs": False}
    written = {**dict.fromkeys(moved, "first"), "rust/Cargo.lock": "", "rust/Cargo.toml": '[workspace.package]\nversion = "1.0.0"\n',
               "rust/crates/facts/Cargo.toml": '[package]\nname = "facts"\n',
               "rust/crates/rime-ptx/Cargo.toml": '[package]\nname = "rime-ptx"\n[dependencies]\nfacts = { path = "../facts" }\n',
               f"{codegen}/mod.rs": "mod machine;\npub mod protocol;\n#[cfg(not(rime_auditor))]\npub mod rows;\n"
                                    "#[cfg(not(any(miri, rime_auditor)))]\nmod certify;\n"}
    for name, text in written.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    def digest() -> str:
        return subprocess.run([sys.executable, str(ROOT / "tools/rust_inputs.py"), "auditor-digest"], cwd=tmp_path, check=True,
                              stdout=subprocess.PIPE, text=True).stdout

    for name, moves in moved.items():
        before = digest()
        (tmp_path / name).write_text("second")
        assert (digest() != before) == moves, name


def test_a_version_bump_alone_moves_only_what_reads_the_version(tmp_path: Path) -> None:
    """`rime/parts.json`: bumping the workspace's version, where a release does (its manifest and its locks),
    moves the digests of what reads its version, and no other."""
    sys.path.insert(0, str(ROOT / "rust" / "packaging"))
    import parts

    copied = tmp_path / "repo"
    for rel in (
        "rust-toolchain.toml",
        "src/_rime.pyi",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "rust/packaging/rime/__init__.py",
        "rust/packaging/rime/_pjrt_cuda.py",
    ):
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
    assert "ResidualCalibrator" not in moved, sorted(moved)
    assert after["files"]["librime_xla.so"] == before["files"]["librime_xla.so"]
    # `rime-pjrt/src/serial.rs` embeds `CARGO_PKG_VERSION`, so the PJRT plugin digest tracks it.
    assert after["files"]["librime_pjrt_cuda.so"] != before["files"]["librime_pjrt_cuda.so"]


def test_a_change_behind_a_name_moves_its_digest(tmp_path: Path) -> None:
    """`rime/parts.json`: a change to what a name's file imports through `crate::`, moves that name's digest, and not
    the library's, which reaches none of it."""
    sys.path.insert(0, str(ROOT / "rust" / "packaging"))
    import parts

    copied = tmp_path / "repo"
    for rel in (
        "rust-toolchain.toml",
        "src/_rime.pyi",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "rust/packaging/rime/__init__.py",
        "rust/packaging/rime/_pjrt_cuda.py",
    ):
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

