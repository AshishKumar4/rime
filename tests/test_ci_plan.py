"""Behavioral tests for Rime CI merge-reuse soundness, matrix derivation, and test bundles."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

from tools.ci.plan import (
    JOB_NAME_TO_CELL,
    KANI_CELLS,
    LANES,
    MIRI_CELLS,
    RUST_SHARD_COUNT,
    compute_ci_plan,
    credit,
    extract_passed_cells,
    seeds,
    settled,
)
from tools.ci import kani_share, source_times
from tools.ci.setup_env import CUDA_HEADER_MTIME_NS, build_env_and_path, stage_cuda_headers
from tools.ci.test_bundle import (
    SECONDS,
    pack_bundle,
    parse_cargo_messages,
    partition_manifest,
    run_bundle,
    test_key,
)


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(root: Path, files: dict[str, str], *, renames: str = "true") -> str:
    _git(root, "init", "-b", "main")
    _git(root, "config", "diff.renames", renames)
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "base")
    return _git(root, "rev-parse", "HEAD")


class MergeCreditTests(TestCase):
    CELLS = frozenset(JOB_NAME_TO_CELL.values())

    def credited(self, repo: Path, *, topic: dict[str, str], main: dict[str, str], amend: dict[str, str] | None = None) -> set[str]:
        """The cells a branch's run is credited for once main, itself changed, merges it. A file of "" is removed."""
        def write(files: dict[str, str]) -> None:
            for rel, text in files.items():
                (repo / rel).parent.mkdir(parents=True, exist_ok=True)
                (repo / rel).write_text(text) if text else (repo / rel).unlink()
            _git(repo, "add", "-A")

        _git(repo, "checkout", "-q", "-b", "topic")
        write(topic)
        _git(repo, "commit", "-qm", "topic")
        branch = _git(repo, "rev-parse", "HEAD")
        _git(repo, "checkout", "-q", "main")
        write(main)
        _git(repo, "commit", "-qm", "main")
        _git(repo, "merge", "-q", "--no-ff", "--no-edit", "topic")
        if amend:
            write(amend)
            _git(repo, "commit", "-q", "--amend", "--no-edit")
        return credit(repo, "HEAD", [("1", branch), ("2", "0" * 40)], lambda _: JOB_NAME_TO_CELL)

    def test_a_branchs_run_is_credited_for_the_cells_that_read_nothing_main_changed(self):
        # In the first, main changes a method and the branch calls it from a file of another crate: each compiles alone and
        # the merge, which is clean, does not.
        for changed, readers in (
            ("rust/crates/rime-pjrt/src/client.rs", self.CELLS - {"proofs"}),
            ("tools/unknown.sh", self.CELLS),
            ("docs/index.md", set()),
            ("rust/lean/Rime/Ptx/Tma.lean", {"proofs"}),
            ("rust/lean/Generated/RimePtx/Funs.lean", {"extraction", "proofs"}),
            ("rust/verus/rime_fs_abi.rs", {"verus", "packages-x86_64", "packages-aarch64"}),
            ("tools/kani.shared.py", self.CELLS),
            (".github/workflows/runtime.yml", {"runtime", "emulated-1", "emulated-2"}),
            ("tools/miri_checks.sh", {*MIRI_CELLS}),
            ("tests/test_calibrator.py", {"packages-x86_64", "packages-aarch64"}),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                _init_repo(repo, {changed: "old\n"})
                credited = self.credited(repo, topic={"rust/crates/rime-pjrt-client/tests/plugin.rs": "call\n"}, main={changed: "new\n"})
                self.assertEqual(credited, self.CELLS - readers, changed)

    def test_an_edit_that_follows_a_rename_or_is_made_in_the_merge_is_credited_for_nothing(self):
        module = "".join(f"pub fn step_{i}(x: u32) -> u32 {{ x + {i} }}\n" for i in range(40))
        old, new = "rust/crates/rime-ptx/src/walk.rs", "rust/crates/rime-ptx/src/walk/mod.rs"
        renamed, edited = {old: "", new: module}, {old: "// edited\n" + module}
        for topic, main, amend in ((renamed, edited, None), (edited, renamed, None), (renamed, {"docs/a.md": "a"}, {"rust/b.rs": "b"})):
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                _init_repo(repo, {old: module})
                self.assertEqual(self.credited(repo, topic=topic, main=main, amend=amend) & {"rust-1", "rust-clippy"}, set())

    def test_a_branch_runs_again_only_the_cells_that_read_what_it_changed_since_each_passed(self):
        jobs = {"1": ["Miri UB checks (rime-pjrt)", "Verus SMT verification", "Build, test & package (linux-x86_64, packages)"],
                "2": ["Lean 4 proofs & audit"]}
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            first = _init_repo(repo, {"rust/lib.rs": "a\n", "rust/lean/Rime.lean": "a\n", "tests/test_calibrator.py": "a\n"})
            for path in ("rust/lean/Rime.lean", "tests/test_calibrator.py"):
                (repo / path).write_text("b\n")
                _git(repo, "commit", "-qam", path)
            second = _git(repo, "rev-parse", "HEAD~1")
            runs = [("2", second), ("1", first)]
            self.assertEqual(credit(repo, "HEAD", runs, jobs.__getitem__), {"proofs", "miri-pjrt", "verus"})
            (repo / "rust/lib.rs").write_text("b\n")
            _git(repo, "commit", "-qam", "lib")
            self.assertEqual(credit(repo, "HEAD", runs, jobs.__getitem__), set())

    def test_a_crates_kani_shares_check_each_of_its_harnesses_once(self):
        names = [f"m{i % 3}::proof_{i:02}" for i in range(7)]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            for crate, held in (("rime_algebra", names), ("rime_facts", ["other"])):
                built = target / "x86_64-unknown-linux-gnu/debug/deps" / f"{crate}.kani-metadata.json"
                built.parent.mkdir(parents=True, exist_ok=True)
                built.write_text(json.dumps({"crate_name": crate, "proof_harnesses": [{"pretty_name": name} for name in held]}))
            found = kani_share.harnesses(target, "rime-algebra")
        shares = [kani_share.share(found, f"{i}/3") for i in (1, 2, 3)]
        self.assertEqual(sorted(sum(shares, [])), sorted(names))

    def test_a_push_that_moves_no_kept_key_runs_nothing_a_branch_passed(self):
        self.assertEqual(seeds({"rust/crates/rime-ptx/src/lib.rs", "rust/lean/Rime.lean", "docs/a.md"}), set())
        self.assertEqual(seeds({"rust/lean/lake-manifest.json"}), {"proofs"})
        self.assertEqual(seeds(None), self.CELLS - {"packages-aarch64"})

    def test_mains_push_makes_the_builds_branches_start_from_and_runs_no_test(self):
        def pushed(passed: set[str], seeded: set[str]) -> dict:
            return compute_ci_plan(ref="refs/heads/main", job_input="", upload_artifacts=False, packages_only=False,
                                   candidate=False, run_number=4, passed_cells=settled(passed, seeded), keeps=True)

        def runs(plan: dict) -> set[str]:
            return {name for name, given in plan.items() if given and given is not plan["lane"] and name != "jobs"}

        merged = pushed(set(), set())
        # Kani's harnesses too, which no branch runs unasked.
        self.assertEqual(runs(merged), {"run_clippy", "run_rust_build", "run_packages", "packages_matrix", "run_proofs",
                                        "run_runtime", "runtime_tests", "emulated_shares", "run_kani", "kani_matrix"})
        self.assertEqual(len(merged["kani_matrix"]), len(KANI_CELLS))
        self.assertEqual(merged["emulated_shares"], ["1/2"])
        # What its branch passed on the same sources it leaves too, but the toolchain that a moved key makes again.
        self.assertEqual(runs(pushed(set(self.CELLS), set())), set())
        self.assertEqual(runs(pushed(set(self.CELLS), {"verus", "miri-boundaries"})), {"run_verus", "run_miri", "miri_matrix"})


class CiMatrixDerivationTests(TestCase):
    def test_same_sha_rc_wheel_credit_skips_packages_while_running_missing_rust_cells(self):
        passed = extract_passed_cells(
            [
                "Verify and build Linux release wheels / Build, test & package (linux-x86_64, packages)",
                "Verify and build Linux release wheels / Build, test & package (linux-aarch64, packages)",
            ]
        )
        self.assertEqual(passed, {"packages-x86_64", "packages-aarch64"})

        plan = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
            candidate=False,
            run_number=7,
            passed_cells=passed,
        )
        self.assertEqual(plan["lane"], "")
        self.assertFalse(plan["run_packages"])
        self.assertEqual(plan["packages_matrix"], [])
        self.assertTrue(plan["run_clippy"])
        self.assertTrue(plan["run_rust_build"])
        self.assertEqual(len(plan["rust_tests_matrix"]), RUST_SHARD_COUNT)
        self.assertTrue(plan["run_verus"])
        self.assertTrue(plan["run_miri"])
        self.assertTrue(plan["run_kani"])
        self.assertEqual(len(plan["kani_matrix"]), len(KANI_CELLS))
        self.assertTrue(plan["run_extraction"] and plan["run_proofs"])
        self.assertTrue(plan["run_runtime"])

    def test_partial_credit_schedules_only_missing_test_and_kani_cells(self):
        passed = {
            "rust-clippy",
            *(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT)),
            "packages-x86_64",
            "verus",
            *MIRI_CELLS,
            *(cell for cell, _ in KANI_CELLS if cell != "crate-proofs"),
            "extraction",
            "proofs",
            "runtime",
            "emulated-2",
        }
        plan = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
            candidate=False,
            run_number=11,
            passed_cells=passed,
        )
        self.assertFalse(plan["run_clippy"])
        self.assertTrue(plan["run_rust_build"])
        last = f"{RUST_SHARD_COUNT}/{RUST_SHARD_COUNT}"
        self.assertEqual(plan["rust_tests_matrix"], [{"part": f"tests {last}", "share": last}])
        self.assertFalse(plan["run_packages"])
        self.assertFalse(plan["run_verus"])
        self.assertFalse(plan["run_miri"])
        self.assertTrue(plan["run_kani"])
        self.assertEqual([e["part"] for e in plan["kani_matrix"]], ["the other crates"])
        self.assertFalse(plan["run_extraction"] or plan["run_proofs"])
        self.assertTrue(plan["run_runtime"])
        self.assertFalse(plan["runtime_tests"])
        self.assertEqual(plan["emulated_shares"], ["1/2"])

    def test_release_keeps_both_linux_arches_and_clippy_isolated(self):
        rc_plan = compute_ci_plan(
            ref="refs/tags/v0.2.23-rc.12",
            job_input="",
            upload_artifacts=True,
            packages_only=True,
            candidate=False,
            run_number=3,
            passed_cells={"packages-x86_64", "packages-aarch64"},
        )
        self.assertTrue(rc_plan["run_packages"])
        self.assertEqual(
            [e["name"] for e in rc_plan["packages_matrix"]],
            ["linux-x86_64", "linux-aarch64"],
        )
        self.assertFalse(rc_plan["run_clippy"])
        self.assertFalse(rc_plan["run_rust_build"])
        self.assertFalse(rc_plan["run_runtime"])

        full_rel = compute_ci_plan(
            ref="refs/tags/v0.2.23",
            job_input="",
            upload_artifacts=True,
            packages_only=False,
            candidate=False,
            run_number=3,
            passed_cells=set(),
        )
        self.assertTrue(full_rel["run_clippy"])
        self.assertTrue(full_rel["run_rust_build"])
        self.assertEqual(len(full_rel["rust_tests_matrix"]), RUST_SHARD_COUNT)
        self.assertEqual(
            [e["name"] for e in full_rel["packages_matrix"]],
            ["linux-x86_64", "linux-aarch64"],
        )
        self.assertFalse(full_rel["run_runtime"])

    def test_a_candidate_runs_every_cell_and_builds_both_architectures(self):
        plans = [
            compute_ci_plan(
                ref="refs/heads/work/rc15-candidate",
                job_input="all",
                upload_artifacts=False,
                packages_only=False,
                candidate=candidate,
                run_number=3,
                passed_cells=set(),
            )
            for candidate in (True, False)
        ]
        candidate, branch = plans
        self.assertEqual([e["name"] for e in candidate["packages_matrix"]], ["linux-x86_64", "linux-aarch64"])
        self.assertEqual({key for key in candidate if candidate[key] != branch[key]},
                         {"packages_matrix", "lane", "run_kani", "kani_matrix"})
        self.assertEqual((len(candidate["kani_matrix"]), branch["kani_matrix"]), (len(KANI_CELLS), []))

    def test_branch_dispatch_modes_and_full_credit_skip(self):
        rust_only = compute_ci_plan(
            ref="refs/heads/work/example",
            job_input="rust",
            upload_artifacts=False,
            packages_only=False,
            candidate=False,
            run_number=4,
            passed_cells=set(),
        )
        # Branch runs take the lanes in turn, and Kani's harnesses run only where asked.
        self.assertEqual({compute_ci_plan(ref="refs/heads/work/example", job_input="all", upload_artifacts=False,
                                          packages_only=False, candidate=False, run_number=number,
                                          passed_cells=set())["lane"] for number in range(2 * LANES)},
                         {str(lane) for lane in range(1, LANES + 1)})
        branch = {job: compute_ci_plan(ref="refs/heads/work/example", job_input=job, upload_artifacts=False,
                                       packages_only=False, candidate=False, run_number=4, passed_cells=set())
                  for job in ("all", "kani")}
        self.assertEqual((branch["all"]["run_kani"], len(branch["kani"]["kani_matrix"])), (False, len(KANI_CELLS)))
        self.assertTrue(rust_only["run_clippy"])
        self.assertTrue(rust_only["run_rust_build"])
        self.assertFalse(rust_only["run_packages"])
        self.assertFalse(rust_only["run_runtime"])

        all_passed = {
            "rust-clippy",
            *(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1)),
            "packages-x86_64",
            "verus",
            *MIRI_CELLS,
            *(cell for cell, _ in KANI_CELLS),
            "extraction",
            "proofs",
            "runtime",
            "emulated-1",
            "emulated-2",
        }
        fully_credited = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
            candidate=False,
            run_number=4,
            passed_cells=all_passed,
        )
        for flag in (
            "run_clippy",
            "run_rust_build",
            "run_packages",
            "run_verus",
            "run_miri",
            "run_kani",
            "run_extraction",
            "run_proofs",
            "run_runtime",
        ):
            self.assertFalse(fully_credited[flag], flag)
        self.assertEqual(fully_credited["rust_tests_matrix"], [])
        self.assertEqual(fully_credited["packages_matrix"], [])
        self.assertEqual(fully_credited["kani_matrix"], [])

    def test_setup_env_preserves_venv_symlink_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_bin = root / "sys-python" / "bin"
            base_bin.mkdir(parents=True)
            base_py = base_bin / "python3.12"
            base_py.write_text("", encoding="utf-8")

            venv_bin = root / "ci-venv" / "bin"
            venv_bin.mkdir(parents=True)
            venv_py = venv_bin / "python"
            venv_py.symlink_to(base_py)

            zig_dir = root / "ci-venv" / "lib" / "python3.12" / "site-packages" / "ziglang"
            site = root / "ci-venv" / "lib" / "python3.12" / "site-packages"
            for sub, hdr in (("cuda_runtime", "cuda.h"), ("cuda_nvcc", "crt/host_defines.h"), ("curand", "curand.h")):
                target = site / "nvidia" / sub / "include" / hdr
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("#define CUDA_VERSION 12080\n", encoding="utf-8")
            cuda_dir = stage_cuda_headers(site, root / "cuda-12.8")
            self.assertTrue((cuda_dir / "include" / "cuda.h").is_file())
            self.assertTrue((cuda_dir / "include" / "curand.h").is_file())
            self.assertTrue((cuda_dir / "include" / "crt" / "host_defines.h").is_file())
            self.assertEqual((cuda_dir / "include" / "cuda.h").stat().st_mtime_ns, CUDA_HEADER_MTIME_NS)
            clang_dir = site / "clang" / "native"
            env_lines, path_entries = build_env_and_path(
                mode="packages",
                venv_python=venv_py,
                rust_home=root / "rust-home",
                zig_dir=zig_dir,
                cuda_toolkit=cuda_dir,
                libclang_dir=clang_dir,
            )
            self.assertIn(f"PYO3_PYTHON={venv_py}", env_lines)
            self.assertIn(f"CUDA_TOOLKIT_PATH={cuda_dir}", env_lines)
            self.assertIn(f"LIBCLANG_PATH={clang_dir}", env_lines)
            self.assertNotIn(str(base_py), "\n".join(env_lines))
            self.assertEqual(path_entries, [str(zig_dir), str(venv_bin)])
            self.assertNotIn(str(base_bin), path_entries)

            ptxas = root / "cu13" / "bin" / "ptxas"
            nvdisasm = root / "cu13" / "bin" / "nvdisasm"
            run_env, run_path = build_env_and_path(
                mode="test-run",
                venv_python=venv_py,
                rust_home=root / "rust-home",
                ptxas=ptxas,
                nvdisasm=nvdisasm,
            )
            self.assertIn(f"DEW_PTXAS={ptxas}", run_env)
            self.assertIn("DEW_REQUIRE_PTXAS=1", run_env)
            self.assertIn(f"DEW_NVDISASM={nvdisasm}", run_env)
            self.assertIn("DEW_REQUIRE_NVDISASM=1", run_env)
            self.assertEqual(run_path, [str(venv_bin)])

    def test_source_times_restores_matching_root_files_and_bumps_changed_files(self):
        from tools.ci.source_times import keep, restore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synced = root / "synced"
            rel = Path("rust-toolchain.toml")
            src = Path(__file__).resolve().parents[1] / rel
            dst = synced / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            old_ns = 1_700_000_000_000_000_000
            os.utime(dst, ns=(old_ns, old_ns))
            rec = root / "source-times.json"
            keep(rec, root=synced)
            # Re-creating synced file with fresh mtime restores old_ns only when content matches.
            dst.write_bytes(src.read_bytes())
            restore(rec, root=synced)
            self.assertEqual(dst.stat().st_mtime_ns, old_ns)
            # Changing bytes stamps a fresh mtime even if source carried an older mtime.
            dst.write_text("changed\n", encoding="utf-8")
            os.utime(dst, ns=(old_ns - 1_000_000_000, old_ns - 1_000_000_000))
            restore(rec, root=synced)
            self.assertGreater(dst.stat().st_mtime_ns, old_ns)


class TestBundleTests(TestCase):
    def _write_fake_test_bin(
        self,
        path: Path,
        tests: list[str],
        *,
        log_path: Path,
        expected_manifest_dir: str,
        expected_helper_rel: str | None = None,
        fail_tests: set[str] | None = None,
        fail_list: bool = False,
    ) -> None:
        fail_list_literal = repr(fail_list)
        script = f"""#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv[1:]
if "--list" in args:
    if {fail_list_literal}:
        sys.stderr.write("cannot list\\n")
        raise SystemExit(2)
    for t in {tests!r}:
        print(f"{{t}}: test")
    print("bench_ignored: benchmark")
    raise SystemExit(0)
assert "--exact" in args, args
assert "--nocapture" in args, args
selected = args[args.index("--") + 1:]
assert os.environ["CARGO_MANIFEST_DIR"].endswith({expected_manifest_dir!r}), os.environ["CARGO_MANIFEST_DIR"]
assert pathlib.Path(os.getcwd()).resolve() == pathlib.Path(os.environ["CARGO_MANIFEST_DIR"]).resolve()
assert pathlib.Path(os.environ["CARGO_TARGET_TMPDIR"]).is_dir()
helper_rel = {expected_helper_rel!r}
if helper_rel is not None:
    helper = pathlib.Path(os.environ["RIME_HIGHS_BUILD_SCRIPT"])
    assert helper == pathlib.Path(os.environ["CARGO_TARGET_DIR"]) / helper_rel, helper
    assert os.access(helper, os.X_OK), helper
assert "--report-time" in args and os.environ["RUSTC_BOOTSTRAP"] == "1", args
with open({str(log_path)!r}, "a", encoding="utf-8") as fh:
    for t in selected:
        fh.write(json.dumps({{"pkg": os.environ["CARGO_PKG_NAME"], "test": t}}) + "\\n")
failed = [t for t in selected if t in {sorted(fail_tests or set())!r}]
for t in selected:
    print(f"test {{t}} ... {{'FAILED' if t in failed else 'ok'}} <0.25{{len(t)}}s>")
raise SystemExit(1 if failed else 0)
"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def test_build_once_pack_and_run_all_shards_exact_cover(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            build_target = root / "build-target"
            run_target = root / "run-target"
            log_path = root / "executed.jsonl"
            for crate in ("rime-alpha", "rime-highs", "rime-single-a", "rime-single-b"):
                (ws / "rust" / "crates" / crate).mkdir(parents=True, exist_ok=True)

            helper = build_target / "release" / "build" / "rime-highs-abc" / "build-script-build"
            helper.parent.mkdir(parents=True, exist_ok=True)
            helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            helper.chmod(0o755)
            helper_rel = "release/build/rime-highs-abc/build-script-build"

            bins_spec = [
                ("rime-alpha", "rime-alpha", ["lib"], ["t1", "t2", "t3", "t4", "t5", "t6"]),
                ("rime-empty", "rime-empty", ["lib"], []),
                ("rime-highs", "rime-highs", ["lib"], ["h1", "h2"]),
                ("rime-single-a", "cert_a", ["test"], ["only_a"]),
                ("rime-single-b", "cert_b", ["test"], ["only_b"]),
            ]
            cargo_lines: list[str] = [
                json.dumps(
                    {
                        "reason": "build-script-executed",
                        "env": [["RIME_HIGHS_BUILD_SCRIPT", str(helper)]],
                    }
                ),
            ]
            pkg_info: dict[str, tuple[str, str]] = {}
            for pkg, target, kind, tests in bins_spec:
                (ws / "rust" / "crates" / pkg).mkdir(parents=True, exist_ok=True)
                exe = build_target / "release" / "deps" / f"{target}-deadbeef"
                self._write_fake_test_bin(
                    exe,
                    tests,
                    log_path=log_path,
                    expected_manifest_dir=f"rust/crates/{pkg}",
                    expected_helper_rel=helper_rel if pkg == "rime-highs" else None,
                )
                pkg_id = f"path+file://{ws}/rust/crates/{pkg}#0.2.23"
                pkg_info[pkg_id] = (pkg, "0.2.23")
                cargo_lines.append(
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "package_id": pkg_id,
                            "manifest_path": str(ws / "rust" / "crates" / pkg / "Cargo.toml"),
                            "target": {"name": target, "kind": kind},
                            "profile": {"test": True},
                            "executable": str(exe),
                        }
                    )
                )

            binaries, helpers = parse_cargo_messages(
                cargo_lines, workspace_root=ws, target_dir=build_target, package_info=pkg_info
            )
            self.assertEqual(helpers, {"RIME_HIGHS_BUILD_SCRIPT": helper_rel})
            bundle = root / "rust-tests.tar.zst"
            manifest = pack_bundle(
                workspace_root=ws,
                target_dir=build_target,
                binaries=binaries,
                helpers=helpers,
                out_path=bundle,
            )

            # Adding an earlier crate/test never shifts any existing test's assigned shard.
            before_shards = {
                (entry["package"], t): idx
                for idx in range(1, RUST_SHARD_COUNT + 1)
                for entry, selected in partition_manifest(manifest["binaries"], idx, RUST_SHARD_COUNT, {})
                for t in selected
            }
            shifted_bins = [
                {
                    "package": "rime-000-new",
                    "pkg_version": "0.2.23",
                    "target": "rime-000-new",
                    "target_kind": ["lib"],
                    "manifest_dir": "rust/crates/rime-000-new",
                    "rel_exe": "release/deps/rime_000_new-1",
                    "tests": ["added_earlier_test"],
                },
                *manifest["binaries"],
            ]
            after_shards = {
                (entry["package"], t): idx
                for idx in range(1, RUST_SHARD_COUNT + 1)
                for entry, selected in partition_manifest(shifted_bins, idx, RUST_SHARD_COUNT, {})
                for t in selected
                if entry["package"] != "rime-000-new"
            }
            self.assertEqual(before_shards, after_shards)
            for entry in shifted_bins:
                shares = [
                    len(selected)
                    for idx in range(1, RUST_SHARD_COUNT + 1)
                    for each, selected in partition_manifest(shifted_bins, idx, RUST_SHARD_COUNT, {})
                    if each["package"] == entry["package"]
                ]
                self.assertEqual(sum(shares), len(entry["tests"]))
                self.assertLessEqual(max(shares, default=0), -(-len(entry["tests"]) // RUST_SHARD_COUNT))
            self.assertGreaterEqual(
                len(set(before_shards.values())),
                3,
                f"expected tests to spread across multiple shards, got {before_shards}",
            )

            # Run every shard into a clean target dir without any Cargo build state, each test's seconds kept.
            (ws / SECONDS).parent.mkdir(parents=True)
            (ws / SECONDS).write_text("{}")
            kept: dict[str, float] = {}
            for idx in range(1, RUST_SHARD_COUNT + 1):
                rc = run_bundle(
                    bundle_path=bundle,
                    workspace_root=ws,
                    target_dir=run_target,
                    share=f"{idx}/{RUST_SHARD_COUNT}",
                    extra_args=["--nocapture"],
                    seconds_out=root / "seconds.json",
                )
                self.assertEqual(rc, 0)
                kept.update(json.loads((root / "seconds.json").read_text()))
            self.assertEqual(kept, {test_key(entry, test): float(f"0.25{len(test)}")
                                    for entry in manifest["binaries"] for test in entry["tests"]})

            executed = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            got_pairs = [(row["pkg"], row["test"]) for row in executed]
            expected_pairs = [(pkg, t) for pkg, _, _, tests in bins_spec for t in tests]
            self.assertEqual(len(got_pairs), len(set(got_pairs)))
            self.assertEqual(sorted(got_pairs), sorted(expected_pairs))

    def test_failing_list_fails_pack_and_failing_test_keeps_running_remaining_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            build_target = root / "build-target"
            run_target = root / "run-target"
            log_path = root / "executed.jsonl"
            for crate in ("crate-a", "crate-b"):
                (ws / "rust" / "crates" / crate).mkdir(parents=True, exist_ok=True)

            bad_exe = build_target / "release" / "deps" / "bad-1"
            self._write_fake_test_bin(
                bad_exe, ["a"], log_path=log_path, expected_manifest_dir="rust/crates/crate-a", fail_list=True
            )
            with self.assertRaises(RuntimeError):
                pack_bundle(
                    workspace_root=ws,
                    target_dir=build_target,
                    binaries=[
                        {
                            "package": "crate-a",
                            "pkg_version": "0.1.0",
                            "target": "crate-a",
                            "target_kind": ["lib"],
                            "manifest_dir": "rust/crates/crate-a",
                            "rel_exe": "release/deps/bad-1",
                        }
                    ],
                    helpers={},
                    out_path=root / "bad.tar.zst",
                )

            exe_a = build_target / "release" / "deps" / "crate_a-1"
            exe_b = build_target / "release" / "deps" / "crate_b-1"
            self._write_fake_test_bin(
                exe_a,
                ["boom"],
                log_path=log_path,
                expected_manifest_dir="rust/crates/crate-a",
                fail_tests={"boom"},
            )
            self._write_fake_test_bin(
                exe_b,
                ["still_runs"],
                log_path=log_path,
                expected_manifest_dir="rust/crates/crate-b",
            )
            bundle = root / "nofailfast.tar.zst"
            pack_bundle(
                workspace_root=ws,
                target_dir=build_target,
                binaries=[
                    {
                        "package": "crate-a",
                        "pkg_version": "0.1.0",
                        "target": "crate-a",
                        "target_kind": ["lib"],
                        "manifest_dir": "rust/crates/crate-a",
                        "rel_exe": "release/deps/crate_a-1",
                    },
                    {
                        "package": "crate-b",
                        "pkg_version": "0.1.0",
                        "target": "crate-b",
                        "target_kind": ["lib"],
                        "manifest_dir": "rust/crates/crate-b",
                        "rel_exe": "release/deps/crate_b-1",
                    },
                ],
                helpers={},
                out_path=bundle,
            )
            (ws / SECONDS).parent.mkdir(parents=True)
            (ws / SECONDS).write_text("{}")
            rc = run_bundle(
                bundle_path=bundle,
                workspace_root=ws,
                target_dir=run_target,
                share="1/1",
                extra_args=["--nocapture"],
            )
            self.assertEqual(rc, 1)
            executed = [json.loads(line)["test"] for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sorted(executed), ["boom", "still_runs"])

    def test_shares_are_evened_by_measured_seconds_and_an_unmeasured_test_stays_where_its_identity_put_it(self):
        """Two certificates of 281 s each held one share 335 s while the others took 48 to 184 (2026-12-31)."""
        certificates = {"package": "rime-ptx", "target": "ptxas_codegen_cert", "target_kind": ["test"],
                        "tests": [f"cert_{i}" for i in range(2 * RUST_SHARD_COUNT)]}
        light = {"package": "rime-ptx", "target": "rime_ptx", "target_kind": ["lib"],
                 "tests": [f"case_{i}" for i in range(60)]}
        binaries = [certificates, light]

        def shares(seconds: dict[str, float]) -> dict[str, int]:
            return {test_key(entry, test): idx for idx in range(1, RUST_SHARD_COUNT + 1)
                    for entry, selected in partition_manifest(binaries, idx, RUST_SHARD_COUNT, seconds) for test in selected}

        unmeasured = shares({})
        # The two certificates that their identity puts in one share are the dear ones.
        [dear] = [pair for share in range(1, RUST_SHARD_COUNT + 1)
                  if len(pair := [key for key in unmeasured if "cert_" in key and unmeasured[key] == share]) == 2][:1]
        seconds = {test_key(certificates, test): 1.0 for test in certificates["tests"]} | dict.fromkeys(dear, 281.0)
        # Half the light ones measured, some of them at no time at all, which moves nothing.
        seconds |= {test_key(light, test): float(index % 3) for index, test in enumerate(light["tests"][:30])}
        evened = shares(seconds)
        self.assertEqual(evened.keys(), unmeasured.keys())
        self.assertNotEqual(evened[dear[0]], evened[dear[1]])
        self.assertEqual({key: evened[key] for key in unmeasured if key not in seconds},
                         {key: unmeasured[key] for key in unmeasured if key not in seconds})
        self.assertEqual(evened, shares(dict(reversed(seconds.items()))))

    def test_rejects_malformed_cargo_json_unrecognized_list_and_empty_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            build_target = root / "build-target"
            (ws / "rust" / "crates" / "crate-a").mkdir(parents=True, exist_ok=True)

            with self.assertRaises(ValueError):
                parse_cargo_messages(
                    ["not valid json"], workspace_root=ws, target_dir=build_target, package_info={}
                )

            weird = build_target / "release" / "deps" / "weird-1"
            weird.parent.mkdir(parents=True, exist_ok=True)
            weird.write_text(f"#!{sys.executable}\nprint('unexpected banner line')\n", encoding="utf-8")
            weird.chmod(0o755)
            with self.assertRaises(ValueError):
                pack_bundle(
                    workspace_root=ws,
                    target_dir=build_target,
                    binaries=[
                        {
                            "package": "crate-a",
                            "pkg_version": "0.1.0",
                            "target": "crate-a",
                            "target_kind": ["lib"],
                            "manifest_dir": "rust/crates/crate-a",
                            "rel_exe": "release/deps/weird-1",
                        }
                    ],
                    helpers={},
                    out_path=root / "weird.tar.zst",
                )

            empty = build_target / "release" / "deps" / "empty-1"
            empty.write_text(f"#!{sys.executable}\nprint('only_bench: benchmark')\n", encoding="utf-8")
            empty.chmod(0o755)
            with self.assertRaises(RuntimeError):
                pack_bundle(
                    workspace_root=ws,
                    target_dir=build_target,
                    binaries=[
                        {
                            "package": "crate-a",
                            "pkg_version": "0.1.0",
                            "target": "crate-a",
                            "target_kind": ["lib"],
                            "manifest_dir": "rust/crates/crate-a",
                            "rel_exe": "release/deps/empty-1",
                        }
                    ],
                    helpers={},
                    out_path=root / "empty.tar.zst",
                )


class SourceTimesTests(TestCase):
    def test_a_checkout_gets_back_the_times_of_the_files_it_did_not_change_and_the_others_are_newer_than_any_build(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            subprocess.run(["git", "init", "-q"], check=True)
            for name in ("same.rs", "changed.rs"):
                Path(name).write_text(name)
                os.utime(name, (1_000, 1_000))
            subprocess.run(["git", "add", "."], check=True)
            source_times.keep(Path("record.json"))

            # The checkout wrote its files before another run built and kept the directory this one restores.
            built = Path("target")
            built.write_text("")
            for name, text in (("same.rs", "same.rs"), ("changed.rs", "other"), ("new.rs", "new")):
                Path(name).write_text(text)
                os.utime(name, (2_000, 2_000))
            subprocess.run(["git", "add", "new.rs"], check=True)
            source_times.restore(Path("record.json"))
            self.assertEqual(os.stat("same.rs").st_mtime, 1_000)
            for name in ("changed.rs", "new.rs"):
                self.assertGreaterEqual(os.stat(name).st_mtime_ns, os.stat(built).st_mtime_ns, name)
