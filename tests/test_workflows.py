"""What GitHub refuses of Rime's workflows before any of their jobs starts, and what they keep for each other."""

import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.ci.plan import JOB_NAME_TO_CELL, RUST_SHARD_COUNT, seeds

LEVELS = ("none", "read", "write")


def _level(permissions: dict[str, str] | str, scope: str) -> int:
    """What `permissions`, as a workflow or a job states them, say of `scope`: those stated leave any other none."""
    if isinstance(permissions, str):  # read-all, write-all
        return LEVELS.index(permissions.removesuffix("-all"))
    return LEVELS.index(permissions.get(scope, "none"))


def test_a_called_workflows_jobs_ask_for_no_more_than_their_caller_grants():
    """GitHub starts no job of a run in which a called workflow's job asks for more than its caller grants, one that
    would be skipped too: v0.2.23-rc.16's tag was pushed and its release run ended at its startup."""
    held = Path(__file__).resolve().parents[1] / ".github/workflows"
    files = {path.name: yaml.safe_load(path.read_text()) for path in held.iterdir() if path.suffix in (".yml", ".yaml")}
    calls, refused = set(), []
    for caller, workflow in files.items():
        for job, stated in workflow["jobs"].items():
            if not stated.get("uses", "").startswith("./.github/workflows/"):
                continue
            called = Path(stated["uses"]).name
            grants = stated.get("permissions", workflow.get("permissions", {}))
            calls.add((caller, called))
            for of, asking in files[called]["jobs"].items():
                asks = asking.get("permissions", files[called].get("permissions", {}))
                for scope in ["every scope"] if isinstance(asks, str) else asks:
                    if _level(asks, scope) > _level(grants, scope):
                        refused.append(f"{caller}'s {job} grants {called}'s {of} too little of {scope}")
    assert ("release.yml", "ci.yml") in calls
    assert not refused, refused


def _cells(job: str) -> set[str]:
    """The cells of the jobs a workflow names `job`, a matrix's among them. The test build runs for any of the tests'."""
    if job == "Build Rust test binaries (linux-x86_64)":
        return {f"rust-{i}" for i in range(1, RUST_SHARD_COUNT + 1)}
    named = re.compile(re.sub(r"\\\$\\\{\\\{.*?\\\}\\\}", ".*", re.escape(job)))
    return {cell for name, cell in JOB_NAME_TO_CELL.items() if named.fullmatch(name)}


def test_main_runs_a_job_that_keeps_each_cache_a_merge_gives_a_new_key():
    """What main alone keeps, as a cache or as an artifact (a step's KEPT), by the files its key is made of: with any of
    them changed main runs a job that keeps it, though the branch it merges passed them all. No branch could start from
    it otherwise. A key of globs is of contents that move with every merge, whose entries are rolled forward from the last."""
    held = Path(__file__).resolve().parents[1] / ".github/workflows"
    savers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for name in ("ci.yml", "runtime.yml"):
        for job in yaml.safe_load((held / name).read_text())["jobs"].values():
            restored = {step.get("id"): step["with"]["key"] if "cache/restore@" in step.get("uses", "") else step["env"]["KEPT"]
                        for step in job.get("steps", ()) if "cache/restore@" in step.get("uses", "") or "KEPT" in step.get("env", {})}
            for step in job.get("steps", ()):
                if re.search("cache/save@|upload-artifact@", step.get("uses", "")) and "refs/heads/main" in step.get("if", ""):
                    key = restored[re.search(r"steps\.([\w-]+)\.outputs\.(?:cache-)?hit", step["if"])[1]]
                    paths = re.findall(r"'([^']+)'", " ".join(re.findall(r"hashFiles\(([^)]*)\)", key)))
                    named = job["name"]
                    for of, value in re.findall(r"matrix\.(\w+) == '([^']+)'", step["if"]):
                        named = named.replace(f"${{{{ matrix.{of} }}}}", value)
                    if not any("*" in path for path in paths):
                        for path in [*paths, *(["rust/Cargo.lock"] if re.search(r"outputs\.(lock|digest)", key) else [])]:
                            savers[key.split("$")[0], path] |= _cells(named)
    assert savers["runtime-plugin-target-", "rust/Cargo.lock"] == {"emulated-1"}
    assert {("rime-rust-base-", "rust/crates/rime-highs/highs_pin.txt"), ("rime-kani-", "rust/Cargo.lock"),
            ("rime-lean-", "rust/lean/lake-manifest.json")} <= savers.keys()
    unkept = {cache: cells for cache, cells in savers.items() if not cells & seeds({cache[1]})}
    assert not unkept, unkept
