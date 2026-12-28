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
ALL_RUST_SHARD_CELLS = frozenset(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1))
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


def creditable_branch_parent(repo: Path, head_sha: str, before_sha: str) -> str | None:
    """Return the branch parent SHA iff `head_sha` is a clean, path-disjoint 2-parent merge.

    Uses `--no-renames` from the unique merge base so rename sources and destinations both
    participate in both path sets, and verifies bit-for-bit `git merge-tree --write-tree`
    equality against `head_sha^{tree}`.
    """
    if not before_sha or before_sha == ZERO_SHA:
        return None
    before_proc = _git(repo, "rev-parse", "--verify", f"{before_sha}^{{commit}}", check=False)
    if before_proc.returncode != 0:
        return None
    before_full = before_proc.stdout.decode().strip()

    parents_proc = _git(repo, "rev-list", "--parents", "-n", "1", head_sha, check=False)
    if parents_proc.returncode != 0:
        return None
    tokens = parents_proc.stdout.decode().split()
    parents = tokens[1:]
    if len(parents) != 2:
        return None
    p1, p2 = parents
    if p1 == before_full and p2 != before_full:
        base, branch = p1, p2
    elif p2 == before_full and p1 != before_full:
        base, branch = p2, p1
    else:
        return None

    mb_proc = _git(repo, "merge-base", "--all", base, branch, check=False)
    if mb_proc.returncode != 0:
        return None
    merge_bases = [line.strip() for line in mb_proc.stdout.decode().splitlines() if line.strip()]
    if len(merge_bases) != 1:
        return None
    merge_base = merge_bases[0]

    f_base = _diff_paths_no_renames(repo, merge_base, base)
    f_branch = _diff_paths_no_renames(repo, merge_base, branch)
    if not f_branch or not f_base.isdisjoint(f_branch):
        return None

    mt_proc = _git(repo, "merge-tree", "--write-tree", base, branch, check=False)
    if mt_proc.returncode != 0:
        return None
    merge_tree = mt_proc.stdout.decode().splitlines()[0].strip() if mt_proc.stdout else ""
    head_tree = _git(repo, "rev-parse", f"{head_sha}^{{tree}}").stdout.decode().strip()
    if not merge_tree or merge_tree != head_tree:
        return None
    return branch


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


def merge_evidence(head_cells: set[str], branch_cells: set[str]) -> set[str]:
    """Union same-SHA evidence with disjoint branch-parent evidence.

    Rust test shards from a disjoint branch parent are credited only as a complete set so a
    partial branch run cannot mask a failing test whose shard shifts across commits or schemes.
    """
    usable_branch = set(branch_cells)
    if not ALL_RUST_SHARD_CELLS.issubset(usable_branch):
        usable_branch -= ALL_RUST_SHARD_CELLS
    return set(head_cells) | usable_branch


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


def collect_passed_cells_from_github(
    repository: str,
    head_sha: str,
    current_run_id: str,
    branch_parent: str | None,
) -> set[str]:
    """Query completed successful job evidence for `head_sha` and optional disjoint `branch_parent`."""
    head_cells = _collect_sha_cells(repository, head_sha, current_run_id, is_head=True)
    branch_cells = (
        _collect_sha_cells(repository, branch_parent, current_run_id, is_head=False)
        if branch_parent
        else set()
    )
    return merge_evidence(head_cells, branch_cells)


def compute_ci_plan(
    *,
    ref: str,
    job_input: str,
    upload_artifacts: bool,
    packages_only: bool,
    run_number: int,
    passed_cells: set[str],
) -> dict[str, Any]:
    """Derive exact per-job run flags and missing-cell matrices for `ci.yml`."""
    effective_job = (job_input or "").strip() or "all"
    if effective_job not in VALID_JOBS:
        raise ValueError(f"unsupported ci job input: {effective_job!r}")

    lane = "" if (upload_artifacts or ref == "refs/heads/main") else str(run_number % 2 + 1)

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

    passed_cells: set[str] = set()
    if not upload_artifacts and event_name == "push" and ref == "refs/heads/main":
        branch_parent = creditable_branch_parent(args.repo, head_sha, before_sha)
        if branch_parent:
            print(
                f"verified clean disjoint merge over {before_sha}: "
                f"also checking passed jobs on branch parent {branch_parent}"
            )
        passed_cells = collect_passed_cells_from_github(
            repository, head_sha, current_run_id, branch_parent
        )
        print(f"passed already: {' '.join(sorted(passed_cells)) or 'nothing'}")

    plan = compute_ci_plan(
        ref=ref,
        job_input=job_input,
        upload_artifacts=upload_artifacts,
        packages_only=packages_only,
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
