#!/usr/bin/env python3
"""Plan which Rime CI cells must run from event inputs and verified prior evidence."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

RUST_SHARD_COUNT = 8
"""The runners the workspace's tests share. Where the auditor changed, every kernel is audited again: 33 minutes of a
runner's time (2026-12-30), whose longest share of five was the median run's longest job."""
VALID_JOBS = frozenset({"all", "rust", "packages", "verus", "miri", "kani", "lean"})
LANES = 3
"""The lanes branch runs share, each job of a lane one run's at a time: one a writer of Rime's three, beside Dew's trains on
the account's 40 runners (Main, 2026-12-31)."""

PACKAGE_X86_64 = {"name": "linux-x86_64", "os": "ubuntu-latest", "glibc": "2.28"}
PACKAGE_AARCH64 = {"name": "linux-aarch64", "os": "ubuntu-24.04-arm", "glibc": "2.28"}

ALGEBRA_KANI_SHARES = 4
"""The runners rime-algebra's harnesses share (`tools/ci/kani_share.py`): 25 minutes of a checker's time, the dearest 2.3,
of which a runner's two cores do two minutes a minute."""

PTX_KANI_SHARES = 3
"""The runners rime-ptx's harnesses share, its two dearest apart: they take four and three minutes, beside others on two
cores longer (2026-12-30)."""

KANI_CELLS: tuple[tuple[str, dict[str, str]], ...] = (
    *(
        (f"algebra-proofs-{i}", {"part": f"rime-algebra {i}/{ALGEBRA_KANI_SHARES}", "crates": "rime-algebra",
                                 "share": f"{i}/{ALGEBRA_KANI_SHARES}"})
        for i in range(1, ALGEBRA_KANI_SHARES + 1)
    ),
    *(
        (f"ptx-proofs-{i}", {"part": f"rime-ptx {i}/{PTX_KANI_SHARES}", "crates": "rime-ptx",
                             "share": f"{i}/{PTX_KANI_SHARES}"})
        for i in range(1, PTX_KANI_SHARES + 1)
    ),
    (
        "crate-proofs",
        {
            "part": "the other crates",
            "crates": "rime-facts rime-canon rime-schedule rime-xla rime-ffi",
        },
    ),
)

MIRI_CELLS = {"miri-pjrt": "rime-pjrt", "miri-xla": "rime-xla", "miri-boundaries": "rime-ffi rime-fs"}
"""The crates each Miri job checks (tools/miri_checks.sh), rime-xla's alone, one test of which is half of all."""

EMULATED_SHARES = {"emulated-1": "1/2", "emulated-2": "2/2"}
"""The shares of the checks of JAX on an emulated GPU (rime-pjrt-cuda's tests/jax_client.py)."""

JOB_NAME_TO_CELL: dict[str, str] = {
    "Build, test & package (linux-x86_64, clippy)": "rust-clippy",
    **{
        f"Build, test & package (linux-x86_64, tests {i}/{RUST_SHARD_COUNT})": f"rust-{i}"
        for i in range(1, RUST_SHARD_COUNT + 1)
    },
    "Build, test & package (linux-x86_64, packages)": "packages-x86_64",
    "Build, test & package (linux-aarch64, packages)": "packages-aarch64",
    "Verus SMT verification": "verus",
    **{f"Miri UB checks ({crates})": cell for cell, crates in MIRI_CELLS.items()},
    **{f"Kani harnesses ({entry['part']})": cell for cell, entry in KANI_CELLS},
    "Aeneas extraction": "extraction",
    "Lean 4 proofs & audit": "proofs",
    "Build and test rime-runtime and rime-pjrt-cuda against CUDA 13.4": "runtime",
    **{f"JAX on the emulated B200 ({share})": cell for cell, share in EMULATED_SHARES.items()},
}
CELLS = frozenset(JOB_NAME_TO_CELL.values())

KANI = frozenset(cell for cell, _ in KANI_CELLS)
LEAN = frozenset({"extraction", "proofs"})
MIRI = frozenset(MIRI_CELLS)
RUNTIME = frozenset({"runtime", *EMULATED_SHARES})
PACKAGES = frozenset({"packages-x86_64", "packages-aarch64"})
READERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("docs/", frozenset()),
    # A wheel is named by a digest of all of rust/ but its proofs in Lean (tools/rust_inputs.py's EXTENSION_BUILD).
    ("rust/docs/", PACKAGES),
    ("rust/spock/", PACKAGES),
    ("site/", frozenset()),
    (".github/workflows/release.yml", frozenset()),
    (".github/workflows/scratch.yml", frozenset()),
    (".github/workflows/caches.yml", frozenset()),
    (".github/workflows/runtime.yml", RUNTIME),
    # The proofs are of the extraction rust/lean holds, whatever the crates it was made from say now.
    ("rust/lean/Rime/", frozenset({"proofs"})),
    ("rust/lean/Rime.lean", frozenset({"proofs"})),
    ("rust/lean/", LEAN),
    ("tools/aeneas_lean.sh", LEAN),
    *((path, CELLS - {"proofs"}) for path in ("rust/crates/", "rust/Cargo.toml", "rust/Cargo.lock", "rust-toolchain.toml")),
    ("rust/verus/", PACKAGES | {"verus"}),
    ("tools/verus.sh", frozenset({"verus"})),
    ("tools/miri.sh", MIRI),
    ("tools/miri_checks.sh", MIRI),
    ("tools/kani.sh", KANI),
    ("tools/ci/kani_share.py", KANI),
    ("tools/ci/kept_newest.sh", frozenset()),
    ("tools/ci/kept.py", frozenset()),
    ("tools/ci/test_seconds.json", frozenset(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1))),
    ("tools/ci/test_seconds.py", frozenset()),
    ("tools/ci/lean_toolchain.sh", frozenset({"proofs"})),
    ("rust/packaging/", PACKAGES),
    ("tests/", PACKAGES),
    ("tools/ci/wheel_deps.sh", PACKAGES),
)
"""The cells that read a file, or what is under a directory. Every cell reads any other."""

SEEDS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"rust/Cargo.lock", "rust/Cargo.toml", "rust-toolchain.toml"}),
        frozenset({"rust-clippy", "packages-x86_64", "runtime", "emulated-1", *(f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1))}),
    ),
    (frozenset({"tools/ci/setup_env.py"}), frozenset({"packages-x86_64"})),
    (frozenset({"rust/crates/rime-highs/build.rs", "rust/crates/rime-highs/highs_pin.txt"}), frozenset({"rust-clippy", "packages-x86_64"})),
    (frozenset({"rust-toolchain.toml", "tools/rust_toolchain.sh", "tools/verus.sh"}), frozenset({"verus"})),
    (frozenset({"rust/Cargo.lock", "tools/rust_toolchain.sh", "tools/miri.sh"}), frozenset({"miri-boundaries"})),
    (frozenset({"rust/Cargo.lock", "tools/rust_toolchain.sh", "tools/kani.sh"}), frozenset({"crate-proofs"})),
    (
        frozenset({"rust/Cargo.lock", "rust-toolchain.toml", "tools/rust_toolchain.sh", "tools/aeneas_lean.sh",
                   "rust/lean/lakefile.toml", "rust/lean/aeneas-ieee754.patch"}),
        frozenset({"extraction"}),
    ),
    (frozenset({"rust/lean/lakefile.toml", "rust/lean/lake-manifest.json", "rust/lean/lean-toolchain"}), frozenset({"proofs"})),
    (frozenset({".github/workflows/runtime.yml"}), RUNTIME),
    (frozenset({".github/workflows/ci.yml"}), CELLS - PACKAGES),
)
"""The paths that make the keys of the builds and toolchains main keeps, and the cells that keep them. Main skipped each
that the branch it merged had passed: no run kept the new key's entry, and every branch after installed or built it again."""


KEEPERS = frozenset({"rust-clippy", "packages-x86_64", "runtime", "emulated-1", "proofs"})
"""The cells that keep a build for every branch to start from, which main alone leaves, beside the test binaries' (`rust-*`,
whose build main makes and whose tests it does not run). Main's push runs these and no other: each merge ran all 24 jobs
again, 88 minutes of the 40 runners the account's repositories share (2026-12-30). A release's candidate runs all of CI on
its commit, and the release again (release.yml)."""


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def _diff_paths_no_renames(repo: Path, old_rev: str, new_rev: str) -> set[str] | None:
    """The paths `new_rev` changed since `old_rev`; None where the checkout holds no `old_rev` commit (a push's
    `before` that created its branch, all zeros, or that a rewrite left behind), which changed what it may have."""
    if _git(repo, "cat-file", "-e", f"{old_rev}^{{commit}}", check=False).returncode:
        return None
    proc = _git(repo, "diff", "--no-renames", "-z", "--name-only", old_rev, new_rev)
    return {
        raw.decode("utf-8", errors="surrogateescape")
        for raw in proc.stdout.split(b"\0")
        if raw
    }


def unread(changed: Iterable[str], cells: Iterable[str]) -> set[str]:
    """Those of `cells` that read none of the `changed` paths."""
    readers = [next((read_by for held, read_by in READERS if path == held or held.endswith("/") and path.startswith(held)), None)
               for path in changed]
    return {cell for cell in cells if all(read_by is not None and cell not in read_by for read_by in readers)}


def seeds(changed: Iterable[str] | None) -> set[str]:
    """The cells that main runs though a branch passed them, where it has `changed` these paths (any, where None): those of
    `SEEDS`, whose caches main alone keeps, under keys these paths make."""
    changed = None if changed is None else set(changed)
    return {cell for paths, cells in SEEDS if changed is None or changed & paths for cell in cells}


def settled(passed: set[str], seeded: set[str]) -> set[str]:
    """The cells main's push leaves, of which `passed` passed already: all but those of `seeded`, the builds it keeps
    (`KEEPERS`) and Kani's, which a branch runs only when asked (`compute_ci_plan`), that no run of the same sources
    made."""
    built = KEEPERS | KANI | {cell for cell in CELLS if cell.startswith("rust-")}
    return (passed | CELLS - built) - seeded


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


def credit(repo: Path, head_sha: str, runs: Iterable[tuple[str, str]], jobs_of: Callable[[str], Iterable[str]]) -> set[str]:
    """The cells of `runs`, each its id and commit, that passed on a tree with the same of all they read as `head_sha`'s.
    `jobs_of` a run names its jobs that succeeded. That main and a branch changed no path both did says nothing of their
    merge, for one may call what the other changed: a run counts for the trees it ran on alone."""
    passed: set[str] = set()
    for run_id, sha in runs:
        if (changed := _diff_paths_no_renames(repo, sha, head_sha)) is None:
            continue
        same = unread(changed, CELLS) - passed
        if same and (found := same & extract_passed_cells(jobs_of(run_id))):
            print(f"run {run_id} of {sha[:9]} passed {' '.join(sorted(found))}")
            passed |= found
    return passed


def recent_runs(repository: str, current_run_id: str) -> Iterable[tuple[str, str]]:
    """The last hundred runs, newest first, of each workflow that has a cell; none of a fork's or a pull request's."""
    for workflow in ("ci.yml", "release.yml", "runtime.yml"):
        for line in _gh_lines(
            f"repos/{repository}/actions/workflows/{workflow}/runs?per_page=100",
            "--jq",
            '.workflow_runs[] | select(.status != "queued" and (.event == "workflow_dispatch" or .event == "push") '
            'and .head_repository.id == .repository.id) | [.id, .head_sha] | @tsv',
        ):
            run_id, sha = line.split("\t")
            if run_id != current_run_id:
                yield run_id, sha


def passed_jobs(repository: str, run_id: str) -> list[str]:
    return _gh_lines(
        "--paginate",
        f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100",
        "--jq",
        '.jobs[] | select(.conclusion == "success") | .name',
    )


def rust_share(i: int) -> dict[str, str]:
    """Rust test share `i`: its job's name, its `test_bundle.py --share`, and the artifact its tests' seconds are shown
    in, which stays the share's own when credit leaves other shares out of a run."""
    share = f"{i}/{RUST_SHARD_COUNT}"
    return {"part": f"tests {share}", "share": share, "seconds": f"test-seconds-{i}"}


def compute_ci_plan(
    *,
    ref: str,
    job_input: str,
    upload_artifacts: bool,
    packages_only: bool,
    candidate: bool,
    run_number: int,
    passed_cells: set[str],
    keeps: bool = False,
) -> dict[str, Any]:
    """Derive exact per-job run flags and missing-cell matrices for `ci.yml`. A run that only `keeps` builds the tests of
    what no run has passed, and runs none. Kani's harnesses run on main, for a candidate and where `kani` is asked, and on
    no other branch's `all`: eight runners a run, for none of the checks a merge waits on (Linux tests, Lean, Verus, Miri;
    Main, 2026-12-31)."""
    effective_job = (job_input or "").strip() or "all"
    if effective_job not in VALID_JOBS:
        raise ValueError(f"unsupported ci job input: {effective_job!r}")

    on_main = ref == "refs/heads/main"
    lane = "" if (upload_artifacts or candidate or on_main) else str(run_number % LANES + 1)

    if upload_artifacts:
        run_clippy = not packages_only
        rust_tests_matrix = (
            []
            if packages_only
            else [rust_share(i) for i in range(1, RUST_SHARD_COUNT + 1)]
        )
        rust_build = not packages_only
        packages_matrix = [dict(PACKAGE_X86_64), dict(PACKAGE_AARCH64)]
        run_verus = not packages_only
        miri_matrix = [] if packages_only else [{"crates": crates} for crates in MIRI_CELLS.values()]
        kani_matrix = [] if packages_only else [dict(entry) for _, entry in KANI_CELLS]
        run_extraction = run_proofs = not packages_only
        runtime_tests, emulated_shares = False, []
    else:
        want_rust = effective_job in ("all", "rust")
        run_clippy = want_rust and "rust-clippy" not in passed_cells
        rust_tests_matrix = (
            [
                rust_share(i)
                for i in range(1, RUST_SHARD_COUNT + 1)
                if f"rust-{i}" not in passed_cells
            ]
            if want_rust
            else []
        )
        rust_build, rust_tests_matrix = bool(rust_tests_matrix), [] if keeps else rust_tests_matrix
        packages_matrix = (
            [dict(PACKAGE_X86_64)]
            if effective_job in ("all", "packages") and "packages-x86_64" not in passed_cells
            else []
        )
        if candidate:
            packages_matrix = [dict(PACKAGE_X86_64), dict(PACKAGE_AARCH64)]
        run_verus = effective_job in ("all", "verus") and "verus" not in passed_cells
        miri_matrix = (
            [{"crates": crates} for cell, crates in MIRI_CELLS.items() if cell not in passed_cells]
            if effective_job in ("all", "miri")
            else []
        )
        kani_matrix = (
            [dict(entry) for cell, entry in KANI_CELLS if cell not in passed_cells]
            if effective_job == "kani" or effective_job == "all" and (candidate or on_main)
            else []
        )
        run_extraction, run_proofs = (effective_job in ("all", "lean") and cell not in passed_cells
                                      for cell in ("extraction", "proofs"))
        runtime_tests = effective_job == "all" and "runtime" not in passed_cells
        emulated_shares = (
            [share for cell, share in EMULATED_SHARES.items() if cell not in passed_cells] if effective_job == "all" else []
        )

    return {
        "lane": lane,
        "jobs": " ".join(sorted(passed_cells)),
        "run_clippy": run_clippy,
        "run_rust_build": rust_build,
        "run_rust_tests": bool(rust_tests_matrix),
        "rust_tests_matrix": rust_tests_matrix,
        "run_packages": bool(packages_matrix),
        "packages_matrix": packages_matrix,
        "run_verus": run_verus,
        "run_miri": bool(miri_matrix),
        "miri_matrix": miri_matrix,
        "run_kani": bool(kani_matrix),
        "kani_matrix": kani_matrix,
        "run_extraction": run_extraction,
        "run_proofs": run_proofs,
        "run_runtime": runtime_tests or bool(emulated_shares),
        "runtime_tests": runtime_tests,
        "emulated_shares": emulated_shares,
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
    keeps = event_name == "push" and ref == "refs/heads/main" and not upload_artifacts
    if not upload_artifacts:
        passed_cells = credit(args.repo, head_sha, recent_runs(repository, current_run_id),
                              lambda run_id: passed_jobs(repository, run_id))
        print(f"passed already: {' '.join(sorted(passed_cells)) or 'nothing'}")
        if keeps:
            passed_cells = settled(passed_cells, seeds(_diff_paths_no_renames(args.repo, before_sha, head_sha)))

    plan = compute_ci_plan(
        ref=ref,
        job_input=job_input,
        upload_artifacts=upload_artifacts,
        packages_only=packages_only,
        candidate=candidate,
        run_number=run_number,
        passed_cells=passed_cells,
        keeps=keeps,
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
