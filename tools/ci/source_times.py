#!/usr/bin/env python3
"""Keeps the times of the files a build read, for the next build of a fresh checkout to find it up to date:

    python3 tools/ci/source_times.py keep RECORD       after a build
    python3 tools/ci/source_times.py restore RECORD    before the next, on the build directory the last one left

A checkout writes every file anew, and Cargo builds again each crate that has a file newer than its last build. `restore`
gives its time back to each tracked file that holds the bytes RECORD was kept with, and the time it is now to every other:
another run may have built and kept that directory after this checkout wrote them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def digests(root: Path = Path(".")) -> dict[str, tuple[str, Path]]:
    """The digest of each regular file git tracks here that exists under `root`."""
    listed = subprocess.run(["git", "ls-files", "-z"], stdout=subprocess.PIPE, text=True, check=True).stdout
    out: dict[str, tuple[str, Path]] = {}
    for rel in listed.split("\0"):
        if not rel:
            continue
        full = root / rel
        if full.is_file() and not full.is_symlink():
            out[rel] = (hashlib.sha256(full.read_bytes()).hexdigest(), full)
    return out


def keep(record: Path, root: Path = Path(".")) -> None:
    held = {rel: (digest, os.stat(full).st_mtime_ns) for rel, (digest, full) in digests(root).items()}
    record.write_text(json.dumps(held))


def restore(record: Path, root: Path = Path(".")) -> None:
    held = json.loads(record.read_text()) if record.exists() else {}
    now, same = time.time_ns(), 0
    for rel, (digest, full) in digests(root).items():
        kept, modified = held.get(rel, (None, now))
        same += kept == digest
        os.utime(full, ns=(modified if kept == digest else now,) * 2)
    print(f"{same} of {len(held)} files are as the last build read them")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("keep", "restore"))
    parser.add_argument("record", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    {"keep": keep, "restore": restore}[args.action](args.record, args.root)
