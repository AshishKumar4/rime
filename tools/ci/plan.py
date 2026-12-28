#!/usr/bin/env python3
"""Plan which Rime CI cells must run from event inputs and verified prior evidence."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

RUST_SHARD_COUNT = 5
ZERO_SHA = "0" * 40
VALID_JOBS = frozenset({"all", "rust", "packages", "verus", "miri", "kani", "lean"})

PACKAGE_X86_64 = {"name": "linux-x86_64", "os": "ubuntu-latest", "glibc": "2.28"}
PACKAGE_AARCH64 = {"name": "linux-aarch64", "os": "ubuntu-24.04-arm", "glibc": "2.28"}

KANI_CELLS: tuple[tuple[str, dict[str, str]], ...] = (
    ("algebra-proofs", {"part": "rime-algebra", "crates": "rime-algebra"}),
    ("ptx-proofs", {"part": "rime-ptx", "crates": "rime-ptx"}),
    (
        "crate-proofs",
        {
            "part": "the other crates",
            "crates": "rime-facts rime-canon rime-schedule rime-xla rime-ffi",
        },
    ),
)

KANI = frozenset(cell for cell, _ in KANI_CELLS)
PACKAGES = frozenset({"packages-x86_64", "packages-aarch64"})
READERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("docs/", frozenset()),
    # A wheel is named by a digest of all of rust/ but its proofs in Lean (tools/rust_inputs.py's EXTENSION_BUILD).
    ("rust/docs/", PACKAGES),
    ("rust/spock/", PACKAGES),
    ("site/", frozenset()),
    (".github/workflows/release.yml", frozenset()),
    (".github/workflows/scratch.yml", frozenset()),
    (".github/workflows/runtime.yml", frozenset({"runtime"})),
    ("rust/lean/", frozenset({"lean"})),
    ("tools/aeneas_lean.sh", frozenset({"lean"})),
    ("rust/verus/", PACKAGES | {"verus"}),
    ("tools/verus.sh", frozenset({"verus"})),
    ("tools/miri.sh", frozenset({"miri"})),
    ("tools/miri_checks.sh", frozenset({"miri"})),
    ("tools/kani.sh", KANI),
    ("rust/packaging/", PACKAGES),
    ("tests/", PACKAGES),
    ("tools/ci/wheel_deps.sh", PACKAGES),
)
"""The cells that read a file, or what is under a directory. Every cell reads any other."""

JOB_NAME_TO_CELL: dict[str, str] = {
    "Build, test & package (linux-x86_64, clippy)": "rust-clippy",
    **{
        f"Build, test & package (linux-x86_64, tests {i}/{RUST_SHARD_COUNT})": f"rust-{i}"
        for i in range(1, RUST_SHARD_COUNT + 1)
    },
    "Build, test & package (linux-x86_64, packages)": "packages-x86_64",
    "Build, test & package (linux-aarch64, packages)": "packages-aarch64",
    "Verus SMT verification": "verus",
    "Miri UB checks": "miri",
    "Kani harnesses (rime-algebra)": "algebra-proofs",
    "Kani harnesses (rime-ptx)": "ptx-proofs",
    "Kani harnesses (the other crates)": "crate-proofs",
    "Aeneas Lean 4 proofs & audit": "lean",
    "Build and test rime-runtime and rime-pjrt-cuda against CUDA 13.4": "runtime",
}


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def _diff_paths_no_renames(repo: Path, old_rev: str, new_rev: str) -> set[str]:
    proc = _git(repo, "diff", "--no-renames", "-z", "--name-only", old_rev, new_rev)
    return {
        raw.decode("utf-8", errors="surrogateescape")
        for raw in proc.stdout.split(b"\0")
        if raw
    }


def merged_branch(repo: Path, head_sha: str, before_sha: str) -> str | None:
    """The branch `head_sha` merges into `before_sha`, where it is a merge of two parents and that is one."""
    if not before_sha or before_sha == ZERO_SHA:
        return None
    parents = _git(repo, "rev-list", "--parents", "-n", "1", head_sha).stdout.decode().split()[1:]
    if len(parents) != 2 or before_sha not in parents:
        return None
    parents.remove(before_sha)
    return parents[0]


def unread(changed: Iterable[str], cells: Iterable[str]) -> set[str]:
    """Those of `cells` that read none of the `changed` paths."""
    readers = [next((read_by for held, read_by in READERS if path == held or held.endswith("/") and path.startswith(held)), None)
               for path in changed]
    return {cell for cell in cells if all(read_by is not None and cell not in read_by for read_by in readers)}


def seeds(changed: Iterable[str]) -> set[str]:
    """The cells that main runs though a branch passed them, where it has `changed` these paths: only main keeps a build that
    branches start from, and one is of its lock, its profiles and its toolchain alone."""
    if {"rust/Cargo.lock", "rust/Cargo.toml", "rust-toolchain.toml"}.isdisjoint(changed):
        return set()
    return {"rust-clippy", "runtime", *(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1))}


def extract_passed_cells(job_names: Iterable[str]) -> set[str]:
    """Map completed successful GitHub Actions job display names to cell IDs."""
    cells: set[str] = set()
    for name in job_names:
        leaf = name.rsplit(" / ", 1)[-1].strip()
        cell = JOB_NAME_TO_CELL.get(leaf)
        if cell is not None:
            cells.add(cell)
    return cells


def _gh_lines(*args: str) -> list[str]:
    proc = subprocess.run(
        ["gh", "api", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _collect_sha_cells(
    repository: str,
    sha: str,
    current_run_id: str,
    *,
    is_head: bool,
) -> set[str]:
    ev_filter = (
        '(.event == "workflow_dispatch" or .event == "push")'
        if is_head
        else '(.event == "workflow_dispatch")'
    )
    workflows = ("ci.yml", "release.yml") if is_head else ("ci.yml",)
    passed: set[str] = set()
    for wf in workflows:
        run_ids = _gh_lines(
            "--paginate",
            f"repos/{repository}/actions/workflows/{wf}/runs?head_sha={sha}",
            "--jq",
            f'.workflow_runs[] | select((.id | tostring) != "{current_run_id}" '
            f'and .status != "queued" and {ev_filter}) | .id',
        )
        for run_id in run_ids:
            job_names = _gh_lines(
                "--paginate",
                f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100",
                "--jq",
                '.jobs[] | select(.conclusion == "success") | .name',
            )
            passed.update(extract_passed_cells(job_names))
    rt_ok = _gh_lines(
        f"repos/{repository}/actions/workflows/runtime.yml/runs?head_sha={sha}",
        "--jq",
        '[.workflow_runs[] | select(.conclusion == "success")][0].id // empty',
    )
    if rt_ok:
        passed.add("runtime")
    return passed


def collect_passed_cells_from_github(repo: Path, repository: str, head_sha: str, before_sha: str, current_run_id: str) -> set[str]:
    """The cells that passed on `head_sha`, or on the branch it merges where nothing they read differs between the two
    trees. That main and the branch changed no path both did says nothing of it: one may call what the other changed."""
    passed = _collect_sha_cells(repository, head_sha, current_run_id, is_head=True)
    if branch := merged_branch(repo, head_sha, before_sha):
        changed = _diff_paths_no_renames(repo, branch, head_sha)
        on_branch = _collect_sha_cells(repository, branch, current_run_id, is_head=False)
        kept = unread(changed, on_branch)
        print(f"{branch}, which this merges, passed {len(on_branch)} cells; {len(changed)} paths differ from it, "
              f"which {len(kept)} of those do not read")
        passed |= kept - seeds(_diff_paths_no_renames(repo, before_sha, head_sha))
    return passed


def compute_ci_plan(
    *,
    ref: str,
    job_input: str,
    upload_artifacts: bool,
    packages_only: bool,
    candidate: bool,
    run_number: int,
    passed_cells: set[str],
) -> dict[str, Any]:
    """Derive exact per-job run flags and missing-cell matrices for `ci.yml`."""
    effective_job = (job_input or "").strip() or "all"
    if effective_job not in VALID_JOBS:
        raise ValueError(f"unsupported ci job input: {effective_job!r}")

    lane = "" if (upload_artifacts or candidate or ref == "refs/heads/main") else str(run_number % 2 + 1)

    if upload_artifacts:
        run_clippy = not packages_only
        rust_tests_matrix = (
            []
            if packages_only
            else [
                {"part": f"tests {i}/{RUST_SHARD_COUNT}", "share": f"{i}/{RUST_SHARD_COUNT}"}
                for i in range(1, RUST_SHARD_COUNT + 1)
            ]
        )
        packages_matrix = [dict(PACKAGE_X86_64), dict(PACKAGE_AARCH64)]
        run_verus = not packages_only
        run_miri = not packages_only
        kani_matrix = [] if packages_only else [dict(entry) for _, entry in KANI_CELLS]
        run_lean = not packages_only
        run_runtime = False
    else:
        want_rust = effective_job in ("all", "rust")
        run_clippy = want_rust and "rust-clippy" not in passed_cells
        rust_tests_matrix = (
            [
                {"part": f"tests {i}/{RUST_SHARD_COUNT}", "share": f"{i}/{RUST_SHARD_COUNT}"}
                for i in range(1, RUST_SHARD_COUNT + 1)
                if f"rust-{i}" not in passed_cells
            ]
            if want_rust
            else []
        )
        packages_matrix = (
            [dict(PACKAGE_X86_64)]
            if effective_job in ("all", "packages") and "packages-x86_64" not in passed_cells
            else []
        )
        if candidate:
            packages_matrix = [dict(PACKAGE_X86_64), dict(PACKAGE_AARCH64)]
        run_verus = effective_job in ("all", "verus") and "verus" not in passed_cells
        run_miri = effective_job in ("all", "miri") and "miri" not in passed_cells
        kani_matrix = (
            [dict(entry) for cell, entry in KANI_CELLS if cell not in passed_cells]
            if effective_job in ("all", "kani")
            else []
        )
        run_lean = effective_job in ("all", "lean") and "lean" not in passed_cells
        run_runtime = effective_job == "all" and "runtime" not in passed_cells

    return {
        "lane": lane,
        "jobs": " ".join(sorted(passed_cells)),
        "run_clippy": run_clippy,
        "run_rust_build": bool(rust_tests_matrix),
        "rust_tests_matrix": rust_tests_matrix,
        "run_packages": bool(packages_matrix),
        "packages_matrix": packages_matrix,
        "run_verus": run_verus,
        "run_miri": run_miri,
        "run_kani": bool(kani_matrix),
        "kani_matrix": kani_matrix,
        "run_lean": run_lean,
        "run_runtime": run_runtime,
    }


def _parse_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--write-github-output", action="store_true")
    args = parser.parse_args(argv)

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    ref = os.environ.get("GITHUB_REF", "")
    head_sha = os.environ.get("GITHUB_SHA", "")
    before_sha = os.environ.get("BEFORE", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    current_run_id = os.environ.get("GITHUB_RUN_ID", "")
    run_number = int(os.environ.get("GITHUB_RUN_NUMBER", "1"))
    job_input = os.environ.get("INPUT_JOB", "")
    upload_artifacts = _parse_bool(os.environ.get("INPUT_UPLOAD_ARTIFACTS", ""))
    packages_only = _parse_bool(os.environ.get("INPUT_PACKAGES_ONLY", ""))
    candidate = _parse_bool(os.environ.get("INPUT_CANDIDATE", ""))

    passed_cells: set[str] = set()
    if not upload_artifacts and event_name == "push" and ref == "refs/heads/main":
        passed_cells = collect_passed_cells_from_github(args.repo, repository, head_sha, before_sha, current_run_id)
        print(f"passed already: {' '.join(sorted(passed_cells)) or 'nothing'}")

    plan = compute_ci_plan(
        ref=ref,
        job_input=job_input,
        upload_artifacts=upload_artifacts,
        packages_only=packages_only,
        candidate=candidate,
        run_number=run_number,
        passed_cells=passed_cells,
    )

    serialized: dict[str, str] = {}
    for key, val in plan.items():
        if isinstance(val, bool):
            serialized[key] = "true" if val else "false"
        elif isinstance(val, (list, dict)):
            serialized[key] = json.dumps(val, separators=(",", ":"))
        else:
            serialized[key] = str(val)

    for key, val in serialized.items():
        print(f"{key}={val}")

    if args.write_github_output:
        out_path = os.environ["GITHUB_OUTPUT"]
        with open(out_path, "a", encoding="utf-8") as fh:
            for key, val in serialized.items():
                fh.write(f"{key}={val}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
