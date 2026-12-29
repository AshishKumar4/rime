#!/usr/bin/env python3
"""One share of a crate's Kani harnesses, as `cargo kani`'s arguments, from the build Kani made of it (`cargo kani
--only-codegen`, whose `*.kani-metadata.json` names each harness):

    python3 tools/ci/kani_share.py rust/target/kani rime-algebra 1/2

prints `--exact`, then `--harness NAME` for every Nth of the crate's harnesses by name from the Ith, so a crate's N
shares check each of its harnesses once, and the dearest, whose names run together, fall to every share alike."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def harnesses(target: Path, crate: str) -> list[str]:
    """The proof harnesses Kani's builds of `crate` under `target` name, by name."""
    name = crate.replace("-", "_")
    held = (json.loads(meta.read_text()) for meta in target.rglob("*.kani-metadata.json"))
    return sorted({harness["pretty_name"] for built in held if built["crate_name"] == name
                   for harness in built["proof_harnesses"]})


def share(names: list[str], part: str) -> list[str]:
    """The `part`th of `names` (`I/N`): every Nth from the Ith."""
    index, count = map(int, part.split("/"))
    return names[index - 1::count]


def main(argv: list[str]) -> int:
    target, crate, part = argv
    if not (names := share(harnesses(Path(target), crate), part)):
        raise SystemExit(f"{target} holds no harness of {crate} for its share {part}")
    print("--exact")
    for name in names:
        print("--harness")
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
