"""What GitHub refuses of Rime's workflows before any of their jobs starts."""

from pathlib import Path

import yaml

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
