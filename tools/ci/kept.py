#!/usr/bin/env python3
"""What a CI job made or passed, kept for the same job of every later run, whatever branch it is of:

    python3 tools/ci/kept.py gather "tests 3/8" DIRECTORY [PATH...]   what its newest runs kept of PATHs under DIRECTORY
    python3 tools/ci/kept.py keep DIRECTORY ARCHIVE                   that and what the job added, for `actions/upload-artifact`

Each file is of the inputs its name says the digest of, so what two runs kept goes together. GitHub shows a cache's entry to
the branch that made it alone, unless that is main, which skips what its branches passed: each new branch assembled again
1,100 kernels that every one before it had, ten minutes of its longest job (2026-12-31). An artifact any run may read."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NEWEST = 12
"""The runs whose artifacts a job gathers: a branch pushed often leaves others' among them."""
UNUSED = 3 * 24 * 3600
"""The seconds after which a file that no run made or used since is left out."""
GATHERED = ".gathered"
ARCHIVE = "kept.tar.gz"


def named(job: str) -> str:
    """The name of `job`'s artifact, which may hold no slash."""
    return "kept-" + re.sub(r"[^A-Za-z0-9.]+", "-", job)


def files(directory: Path) -> dict[str, Path]:
    return {path.relative_to(directory).as_posix(): path for path in sorted(directory.rglob("*"))
            if path.is_file() and path.name != GATHERED}


def newest(name: str) -> list[int]:
    """The artifacts of that name that this repository's own runs kept, the newest first: no fork's."""
    listed = subprocess.run(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts?per_page=100&name={name}"],
                            check=True, stdout=subprocess.PIPE).stdout
    ours = [each for each in json.loads(listed)["artifacts"] if not each["expired"]
            and each["workflow_run"]["head_repository_id"] == each["workflow_run"]["repository_id"]]
    return [each["id"] for each in sorted(ours, key=lambda each: each["created_at"], reverse=True)[:NEWEST]]


def gather(job: str, directory: Path, paths: list[str]) -> int:
    """How many files `directory` holds of `paths`, or of all, once what the newest runs of `job` kept is in it."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(NEWEST) as pool:
        def fetched(artifact: int) -> Path:
            zipped = Path(scratch) / str(artifact)
            with zipped.open("wb") as out:
                subprocess.run(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{artifact}/zip"],
                               check=True, stdout=out)
            return zipped

        # The oldest first: a file two of them hold is as lately used as the newer says.
        for zipped in reversed(list(pool.map(fetched, newest(named(job))))):
            with zipfile.ZipFile(zipped) as artifact, artifact.open(ARCHIVE) as packed, tarfile.open(fileobj=packed) as archive:
                archive.extractall(directory, filter="data", members=[
                    each for each in archive if not paths or any(each.name.startswith(f"{path}/") for path in paths)])
    held = files(directory)
    (directory / GATHERED).write_text(json.dumps(list(held)))
    return len(held)


def keep(directory: Path, archive: Path) -> int:
    """How many files the job added to those gathered, all lately used ones of which are packed in `archive`."""
    held, known = files(directory), directory / GATHERED
    before = set(json.loads(known.read_text())) if known.exists() else set()
    with tarfile.open(archive, "w:gz", compresslevel=3) as packed:
        for name, path in held.items():
            if time.time() - path.stat().st_mtime < UNUSED:
                packed.add(path, name)
    return len(held.keys() - before)


def said(**values: object) -> None:
    """The step's outputs, as printed."""
    lines = "".join(f"{key}={value}\n" for key, value in values.items())
    print(lines, end="", flush=True)
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as out:
        out.write(lines)


def main(argv: list[str]) -> int:
    match argv:
        case ["gather", job, directory, *paths]:
            said(name=named(job))
            said(gathered=gather(job, Path(directory), paths))
        case ["keep", directory, archive]:
            said(added=keep(Path(directory), Path(archive)))
        case _:
            raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
