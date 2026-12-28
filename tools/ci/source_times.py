#!/usr/bin/env python3
"""Keeps the times of the files a build read, for the next build of a fresh checkout to find it up to date:

    python3 tools/ci/source_times.py keep RECORD       after a build
    python3 tools/ci/source_times.py restore RECORD    before the next, on the build directory the last one left

A checkout writes every file anew, and Cargo builds again each crate that has a file newer than its last build. `restore`
gives its time back to each tracked file that holds the bytes RECORD was kept with, and the time it is now to every other:
another run may have built and kept that directory after this checkout wrote them.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def digests() -> dict[str, str]:
    """The digest of each regular file git tracks here."""
    listed = subprocess.run(["git", "ls-files", "-z"], stdout=subprocess.PIPE, text=True, check=True).stdout
    paths = [path for path in listed.split("\0") if path and os.path.isfile(path) and not os.path.islink(path)]
    return {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths}


def keep(record: Path) -> None:
    held = {path: (digest, os.stat(path).st_mtime_ns) for path, digest in digests().items()}
    record.write_text(json.dumps(held))


def restore(record: Path) -> None:
    held = json.loads(record.read_text()) if record.exists() else {}
    now, same = time.time_ns(), 0
    for path, digest in digests().items():
        kept, modified = held.get(path, (None, now))
        same += kept == digest
        os.utime(path, ns=(modified if kept == digest else now,) * 2)
    print(f"{same} of {len(held)} files are as the last build read them")


if __name__ == "__main__":
    {"keep": keep, "restore": restore}[sys.argv[1]](Path(sys.argv[2]))
