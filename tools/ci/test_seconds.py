#!/usr/bin/env python3
"""The tests' seconds the shares are balanced by (tools/ci/test_bundle.py's `SECONDS`), folded from what the last runs of
ci.yml showed (their `test-seconds-*` artifacts): each test's from the newest run that ran it. Run by hand and committed,
as what it writes is part of the tree that a share's credit is for:

    python3 tools/ci/test_seconds.py [RUNS]
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

RUNS = 40
"""The newest runs of ci.yml read, a few hours of every branch's."""


def gh(path: str) -> bytes:
    return subprocess.run(["gh", "api", path], check=True, stdout=subprocess.PIPE).stdout


def folded(repository: str, runs: int) -> dict[str, float]:
    """Each test's seconds from the newest of the last `runs` runs of this repository's own that showed it."""
    found: dict[str, float] = {}
    listed = json.loads(gh(f"repos/{repository}/actions/workflows/ci.yml/runs?per_page={runs}"))["workflow_runs"]
    for run in listed:  # The newest first.
        if run["head_repository"]["id"] != run["repository"]["id"]:
            continue
        artifacts = json.loads(gh(f"repos/{repository}/actions/runs/{run['id']}/artifacts?per_page=100"))["artifacts"]
        for artifact in artifacts:
            if artifact["expired"] or not artifact["name"].startswith("test-seconds-"):
                continue
            with zipfile.ZipFile(io.BytesIO(gh(f"repos/{repository}/actions/artifacts/{artifact['id']}/zip"))) as held:
                for name in held.namelist():
                    for key, taken in json.loads(held.read(name)).items():
                        found.setdefault(key, round(taken, 2))
    return found


def main(argv: list[str]) -> int:
    seconds = folded(os.environ.get("GITHUB_REPOSITORY", "AshishKumar4/rime"), int(argv[0]) if argv else RUNS)
    out = Path(__file__).with_name("test_seconds.json")
    out.write_text(json.dumps(seconds, sort_keys=True, indent=0) + "\n", encoding="utf-8")
    print(f"{len(seconds)} tests' seconds -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
