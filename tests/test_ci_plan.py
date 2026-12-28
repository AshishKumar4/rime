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
    RUST_SHARD_COUNT,
    compute_ci_plan,
    creditable_branch_parent,
    extract_passed_cells,
    merge_evidence,
)
from tools.ci import source_times
from tools.ci.setup_env import build_env_and_path
from tools.ci.test_bundle import (
    collect_active_cargo_hashes,
    pack_bundle,
    parse_cargo_messages,
    partition_manifest,
    prune_stale_target_artifacts,
    run_bundle,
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


class DisjointMergeCreditTests(TestCase):
    def _long_module(self, header: str = "// walk module\n") -> str:
        body = "".join(f"pub fn step_{i}(x: u32) -> u32 {{ x + {i} }}\n" for i in range(40))
        return header + body

    def test_rename_plus_edit_on_old_path_blocks_branch_credit(self):
        # Reproduce a topic rename (`walk.rs` -> `walk/mod.rs`) merged cleanly with a main-side
        # edit to `walk.rs`: git propagates the edit into `walk/mod.rs`, so branch CI never tested
        # the merged contents and must NOT be credited.
        for renames_cfg in ("true", "copies"):
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                _init_repo(repo, {"walk.rs": self._long_module(), "other.rs": "pub fn o() {}\n"}, renames=renames_cfg)
                _git(repo, "checkout", "-b", "topic")
                _git(repo, "mv", "walk.rs", "walk_mod.rs")
                (repo / "walk").mkdir()
                _git(repo, "mv", "walk_mod.rs", "walk/mod.rs")
                _git(repo, "commit", "-m", "rename walk.rs -> walk/mod.rs")

                _git(repo, "checkout", "main")
                (repo / "walk.rs").write_text(self._long_module("// edited on main\n"), encoding="utf-8")
                _git(repo, "commit", "-am", "edit walk.rs on main")
                before_sha = _git(repo, "rev-parse", "HEAD")

                _git(repo, "merge", "--no-ff", "--no-edit", "topic")
                head_sha = _git(repo, "rev-parse", "HEAD")

                # Confirm git itself propagated the main edit into the renamed path cleanly.
                self.assertIn("// edited on main", (repo / "walk/mod.rs").read_text(encoding="utf-8"))
                self.assertIsNone(creditable_branch_parent(repo, head_sha, before_sha))

    def test_main_rename_plus_branch_edit_on_old_path_blocks_branch_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo, {"walk.rs": self._long_module()})
            _git(repo, "checkout", "-b", "topic")
            (repo / "walk.rs").write_text(self._long_module("// edited on topic\n"), encoding="utf-8")
            _git(repo, "commit", "-am", "edit walk.rs on topic")

            _git(repo, "checkout", "main")
            (repo / "walk").mkdir()
            _git(repo, "mv", "walk.rs", "walk/mod.rs")
            _git(repo, "commit", "-m", "rename on main")
            before_sha = _git(repo, "rev-parse", "HEAD")

            _git(repo, "merge", "--no-ff", "--no-edit", "topic")
            head_sha = _git(repo, "rev-parse", "HEAD")
            self.assertIsNone(creditable_branch_parent(repo, head_sha, before_sha))

    def test_disjoint_merge_including_unrelated_rename_credits_branch_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo, {"walk.rs": self._long_module(), "other.rs": "pub fn a() -> u32 { 1 }\n"})
            _git(repo, "checkout", "-b", "topic")
            (repo / "walk").mkdir()
            _git(repo, "mv", "walk.rs", "walk/mod.rs")
            _git(repo, "commit", "-m", "rename walk.rs -> walk/mod.rs")
            branch_sha = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "main")
            (repo / "other.rs").write_text("pub fn a() -> u32 { 2 }\n", encoding="utf-8")
            _git(repo, "commit", "-am", "unrelated edit on main")
            before_sha = _git(repo, "rev-parse", "HEAD")

            _git(repo, "merge", "--no-ff", "--no-edit", "topic")
            head_sha = _git(repo, "rev-parse", "HEAD")

            self.assertEqual(creditable_branch_parent(repo, head_sha, before_sha), branch_sha)

            # An extra merge-commit edit invalidates the clean merge-tree check.
            (repo / "smuggled.rs").write_text("pub fn bad() {}\n", encoding="utf-8")
            _git(repo, "add", "smuggled.rs")
            _git(repo, "commit", "--amend", "--no-edit")
            tampered_sha = _git(repo, "rev-parse", "HEAD")
            self.assertIsNone(creditable_branch_parent(repo, tampered_sha, before_sha))

    def test_empty_branch_diff_is_not_credited(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo, {"a.rs": "pub fn a() {}\n"})
            _git(repo, "checkout", "-b", "topic")
            _git(repo, "commit", "--allow-empty", "-m", "empty topic commit")

            _git(repo, "checkout", "main")
            (repo / "a.rs").write_text("pub fn a() { let _ = 1; }\n", encoding="utf-8")
            _git(repo, "commit", "-am", "main edit")
            before_sha = _git(repo, "rev-parse", "HEAD")

            _git(repo, "merge", "--no-ff", "--no-edit", "topic")
            head_sha = _git(repo, "rev-parse", "HEAD")
            self.assertIsNone(creditable_branch_parent(repo, head_sha, before_sha))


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
        self.assertEqual(len(plan["kani_matrix"]), 3)
        self.assertTrue(plan["run_lean"])
        self.assertTrue(plan["run_runtime"])

    def test_partial_credit_schedules_only_missing_test_and_kani_cells(self):
        passed = {
            "rust-clippy",
            "rust-1",
            "rust-2",
            "rust-3",
            "rust-4",
            "packages-x86_64",
            "verus",
            "miri",
            "algebra-proofs",
            "ptx-proofs",
            "lean",
            "runtime",
        }
        plan = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
            run_number=11,
            passed_cells=passed,
        )
        self.assertFalse(plan["run_clippy"])
        self.assertTrue(plan["run_rust_build"])
        self.assertEqual(plan["rust_tests_matrix"], [{"part": "tests 5/5", "share": "5/5"}])
        self.assertFalse(plan["run_packages"])
        self.assertFalse(plan["run_verus"])
        self.assertFalse(plan["run_miri"])
        self.assertTrue(plan["run_kani"])
        self.assertEqual([e["part"] for e in plan["kani_matrix"]], ["the other crates"])
        self.assertFalse(plan["run_lean"])
        self.assertFalse(plan["run_runtime"])

    def test_release_keeps_both_linux_arches_and_clippy_isolated(self):
        rc_plan = compute_ci_plan(
            ref="refs/tags/v0.2.23-rc.12",
            job_input="",
            upload_artifacts=True,
            packages_only=True,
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

    def test_branch_dispatch_modes_and_full_credit_skip(self):
        rust_only = compute_ci_plan(
            ref="refs/heads/work/example",
            job_input="rust",
            upload_artifacts=False,
            packages_only=False,
            run_number=4,
            passed_cells=set(),
        )
        self.assertEqual(rust_only["lane"], "1")
        self.assertTrue(rust_only["run_clippy"])
        self.assertTrue(rust_only["run_rust_build"])
        self.assertFalse(rust_only["run_packages"])
        self.assertFalse(rust_only["run_runtime"])

        all_passed = {
            "rust-clippy",
            *(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1)),
            "packages-x86_64",
            "verus",
            "miri",
            "algebra-proofs",
            "ptx-proofs",
            "crate-proofs",
            "lean",
            "runtime",
        }
        fully_credited = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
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
            "run_lean",
            "run_runtime",
        ):
            self.assertFalse(fully_credited[flag], flag)
        self.assertEqual(fully_credited["rust_tests_matrix"], [])
        self.assertEqual(fully_credited["packages_matrix"], [])
        self.assertEqual(fully_credited["kani_matrix"], [])

    def test_partial_branch_rust_shards_not_credited_on_shifted_suite(self):
        # Topic branch passed shards 1, 3, 4, 5 and failed shard 2 (plus passed non-shard cells).
        branch_partial = {
            "rust-1",
            "rust-3",
            "rust-4",
            "rust-5",
            "rust-clippy",
            "packages-x86_64",
            "verus",
        }
        # Merging a disjoint main commit must drop partial branch Rust shards so a shifted failure
        # cannot be skipped, while preserving non-shard branch credit.
        merged = merge_evidence(head_cells=set(), branch_cells=branch_partial)
        self.assertEqual(merged, {"rust-clippy", "packages-x86_64", "verus"})
        plan = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
            run_number=5,
            passed_cells=merged,
        )
        self.assertEqual(len(plan["rust_tests_matrix"]), RUST_SHARD_COUNT)
        self.assertFalse(plan["run_clippy"])
        self.assertFalse(plan["run_packages"])

        # Complete 5/5 branch Rust shards ARE credited as a whole set.
        branch_full = branch_partial | {"rust-2"}
        self.assertTrue(
            {f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1)}.issubset(
                merge_evidence(head_cells=set(), branch_cells=branch_full)
            )
        )

        # Partial same-SHA HEAD shards remain reusable on HEAD itself (identical suite/partition).
        head_partial = {"rust-1", "rust-3", "rust-4", "rust-5"}
        same_sha_plan = compute_ci_plan(
            ref="refs/heads/main",
            job_input="",
            upload_artifacts=False,
            packages_only=False,
            run_number=5,
            passed_cells=merge_evidence(head_cells=head_partial, branch_cells=set()),
        )
        self.assertEqual(same_sha_plan["rust_tests_matrix"], [{"part": "tests 2/5", "share": "2/5"}])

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
            env_lines, path_entries = build_env_and_path(
                mode="packages",
                venv_python=venv_py,
                rust_home=root / "rust-home",
                zig_dir=zig_dir,
            )
            self.assertIn(f"PYO3_PYTHON={venv_py}", env_lines)
            self.assertNotIn(str(base_py), "\n".join(env_lines))
            self.assertEqual(path_entries, [str(zig_dir), str(venv_bin)])
            self.assertNotIn(str(base_bin), path_entries)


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
    helper = pathlib.Path(os.environ["CARGO_TARGET_DIR"]) / helper_rel
    assert helper.is_file() and os.access(helper, os.X_OK), helper
with open({str(log_path)!r}, "a", encoding="utf-8") as fh:
    for t in selected:
        fh.write(json.dumps({{"pkg": os.environ["CARGO_PKG_NAME"], "test": t}}) + "\\n")
failed = [t for t in selected if t in {sorted(fail_tests or set())!r}]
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

            binaries, extra_files = parse_cargo_messages(
                cargo_lines, workspace_root=ws, target_dir=build_target, package_info=pkg_info
            )
            self.assertEqual(extra_files, [helper_rel])
            bundle = root / "rust-tests.tar.zst"
            manifest = pack_bundle(
                workspace_root=ws,
                target_dir=build_target,
                binaries=binaries,
                extra_files=extra_files,
                out_path=bundle,
            )

            # Adding an earlier crate/test never shifts any existing test's assigned shard.
            before_shards = {
                (entry["package"], t): idx
                for idx in range(1, RUST_SHARD_COUNT + 1)
                for entry, selected in partition_manifest(manifest["binaries"], idx, RUST_SHARD_COUNT)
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
                for entry, selected in partition_manifest(shifted_bins, idx, RUST_SHARD_COUNT)
                for t in selected
                if entry["package"] != "rime-000-new"
            }
            self.assertEqual(before_shards, after_shards)
            self.assertGreaterEqual(
                len(set(before_shards.values())),
                3,
                f"expected tests to spread across multiple shards, got {before_shards}",
            )

            # Run every shard into a clean target dir without any Cargo build state.
            for idx in range(1, RUST_SHARD_COUNT + 1):
                rc = run_bundle(
                    bundle_path=bundle,
                    workspace_root=ws,
                    target_dir=run_target,
                    share=f"{idx}/{RUST_SHARD_COUNT}",
                    extra_args=["--nocapture"],
                )
                self.assertEqual(rc, 0)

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
                    extra_files=[],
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
                extra_files=[],
                out_path=bundle,
            )
            rc = run_bundle(
                bundle_path=bundle,
                workspace_root=ws,
                target_dir=run_target,
                share="1/1",
                extra_args=["--nocapture"],
            )
            self.assertEqual(rc, 1)
            executed = [json.loads(line)["test"] for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(executed, ["boom", "still_runs"])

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
                    extra_files=[],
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
                    extra_files=[],
                    out_path=root / "empty.tar.zst",
                )

    def test_prune_stale_target_artifacts_keeps_active_and_reclaims_old_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            rel = target / "release"
            active_lib = "0123456789abcdef"
            active_bs = "fedcba9876543210"
            stale_hash = "aaaaaaaaaaaaaaaa"

            for p in (
                rel / "deps" / f"librime_ptx-{active_lib}.rlib",
                rel / "deps" / f"rime_ptx-{active_lib}.d",
                rel / "deps" / f"librime_ptx-{stale_hash}.rlib",
                rel / "deps" / "unhashed_keep.txt",
                rel / "build" / f"rime-highs-{active_bs}" / "out" / "libhighs.a",
                rel / "build" / f"rime-highs-{stale_hash}" / "out" / "libhighs.a",
                rel / ".fingerprint" / f"rime-ptx-{active_lib}" / "lib-rime_ptx",
                rel / ".fingerprint" / f"rime-ptx-{stale_hash}" / "lib-rime_ptx",
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"payload")

            lines = [
                json.dumps(
                    {
                        "reason": "compiler-artifact",
                        "filenames": [str(rel / "deps" / f"librime_ptx-{active_lib}.rlib")],
                    }
                ),
                json.dumps(
                    {
                        "reason": "build-script-executed",
                        "out_dir": str(rel / "build" / f"rime-highs-{active_bs}" / "out"),
                    }
                ),
            ]
            active = collect_active_cargo_hashes(lines)
            self.assertEqual(active, {active_lib, active_bs})

            # Below safety threshold, nothing is deleted.
            removed0, _ = prune_stale_target_artifacts(
                target, profile="release", active_hashes=active, min_active_hashes=5
            )
            self.assertEqual(removed0, 0)
            self.assertTrue((rel / "deps" / f"librime_ptx-{stale_hash}.rlib").exists())

            removed, reclaimed = prune_stale_target_artifacts(
                target, profile="release", active_hashes=active, min_active_hashes=2
            )
            self.assertEqual(removed, 3)
            self.assertGreater(reclaimed, 0)
            self.assertTrue((rel / "deps" / f"librime_ptx-{active_lib}.rlib").exists())
            self.assertTrue((rel / "deps" / f"rime_ptx-{active_lib}.d").exists())
            self.assertTrue((rel / "deps" / "unhashed_keep.txt").exists())
            self.assertTrue((rel / "build" / f"rime-highs-{active_bs}" / "out" / "libhighs.a").exists())
            self.assertTrue((rel / ".fingerprint" / f"rime-ptx-{active_lib}" / "lib-rime_ptx").exists())
            self.assertFalse((rel / "deps" / f"librime_ptx-{stale_hash}.rlib").exists())
            self.assertFalse((rel / "build" / f"rime-highs-{stale_hash}").exists())
            self.assertFalse((rel / ".fingerprint" / f"rime-ptx-{stale_hash}").exists())


class SourceTimesTests(TestCase):
    def test_a_fresh_checkout_gets_back_the_times_of_the_files_it_did_not_change(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            subprocess.run(["git", "init", "-q"], check=True)
            for name in ("same.rs", "changed.rs"):
                Path(name).write_text(name)
                os.utime(name, (1_000, 1_000))
            subprocess.run(["git", "add", "."], check=True)
            source_times.keep(Path("record.json"))

            for name, text in (("same.rs", "same.rs"), ("changed.rs", "other")):
                Path(name).write_text(text)
                os.utime(name, (2_000, 2_000))
            source_times.restore(Path("record.json"))
            self.assertEqual([os.stat(name).st_mtime for name in ("same.rs", "changed.rs")], [1_000, 2_000])
