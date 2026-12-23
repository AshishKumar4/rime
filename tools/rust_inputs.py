"""Canonical input sets for Rime's native Rust extension build (`tools/build_rust.sh`).

Provides the single source of truth for:
- `extension-digest`: SHA-256 digest over every file affecting `_rime.abi3.so` (pruning
  `rust/target` and `rust/lean` before descent).
- `sync-except`: top-level subdirectories under `rust/` excluded when syncing sources into the
  build cache via `tools/sync_tree.py`.
- `crate-digest`: SHA-256 digest over every file of one crate's own build, which its Lean extraction
  (`tools/aeneas_lean.sh`) is kept by.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

RUST_ROOT = "rust"
CARGO_EXCLUDED_SUBDIRS = ("target", "lean")
CARGO_EXTRA_FILES = ("rust-toolchain.toml", "licenses/highs-LICENSE")
EXTENSION_TOOL_FILES = (
    "tools/build_rust.sh",
    "tools/sync_tree.py",
    "tools/rust_toolchain.sh",
    "tools/rust_inputs.py",
)
EXTENSION_BUILD = (RUST_ROOT, *CARGO_EXTRA_FILES, *EXTENSION_TOOL_FILES)
_CHUNK_BYTES = 1 << 16


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def iter_files(root: Path, paths: tuple[str, ...], *, exclude_rust_subdirs: bool = True) -> Iterator[Path]:
    """Yield files under `root` belonging to `paths` in deterministic sorted order, pruning excluded
    subdirectories (`rust/target`, `rust/lean`, and any nested `target`) before descending."""
    excluded = set(CARGO_EXCLUDED_SUBDIRS) if exclude_rust_subdirs else set()
    for name in paths:
        target = root / name
        try:
            os.lstat(target)
        except FileNotFoundError:
            continue
        st = os.stat(target)
        if stat.S_ISREG(st.st_mode):
            yield target
            continue
        if not stat.S_ISDIR(st.st_mode):
            continue
        for dirpath, dirnames, filenames in os.walk(target, followlinks=False, onerror=_raise_walk_error):
            current = Path(dirpath)
            at_rust_root = name == RUST_ROOT and current == target
            dirnames[:] = sorted(
                d for d in dirnames
                if d != "target" and not (at_rust_root and d in excluded)
            )
            for fname in sorted(filenames):
                candidate = current / fname
                if stat.S_ISREG(os.stat(candidate).st_mode):
                    yield candidate


def crate_build(root: Path, crate: str) -> tuple[str, ...]:
    """What the library of workspace crate `crate` is built of: its files and those of every workspace crate it
    depends on (`UNBUILT` aside), any file elsewhere one of them takes as a module (`#[path]`), the workspace's
    manifest and lock, and the toolchain."""
    held = {tomllib.loads(path.read_text())["package"]["name"]: path.parent
            for path in sorted((root / RUST_ROOT / "crates").glob("*/Cargo.toml"))}
    built, left = set(), [crate]
    while left:
        if (name := left.pop()) in built:
            continue
        built.add(name)
        manifest = tomllib.loads((held[name] / "Cargo.toml").read_text())
        for table in (manifest, *manifest.get("target", {}).values()):
            for kind in ("dependencies", "build-dependencies"):
                left += [each.get("package", key) if isinstance(each, dict) else key
                         for key, each in table.get(kind, {}).items()
                         if (each.get("package", key) if isinstance(each, dict) else key) in held]
    parts = [path.relative_to(root).as_posix() for name in sorted(built) for path in sorted(held[name].iterdir())
             if path.name not in UNBUILT]
    taken = {os.path.relpath(path.parent / module, root) for part in parts for path in iter_files(root, (part,))
             if path.suffix == ".rs" for module in re.findall(r'#\[path\s*=\s*"([^"]+)"\]', path.read_text())}
    return (*parts, *sorted(taken), f"{RUST_ROOT}/Cargo.toml", f"{RUST_ROOT}/Cargo.lock", "rust-toolchain.toml")


UNBUILT = ("tests", "benches", "examples", "target")
"""A crate's directories that no build of its library reads."""


def digest_of(root: Path, paths: tuple[str, ...]) -> bytes:
    """Stream-hash every file of `paths` under `root`."""
    digest = hashlib.sha256()
    for path in iter_files(root, paths, exclude_rust_subdirs=True):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        with path.open("rb") as fh:
            while chunk := fh.read(_CHUNK_BYTES):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.digest()


def extension_digest(root: Path = Path(".")) -> bytes:
    """Stream-hash every file in `EXTENSION_BUILD` under `root`."""
    return digest_of(root, EXTENSION_BUILD)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extension-digest":
        print(extension_digest(Path(".")).hex())
    elif cmd == "sync-except":
        print("\n".join(CARGO_EXCLUDED_SUBDIRS))
    elif cmd == "crate-digest" and len(sys.argv) > 2:
        print(digest_of(Path("."), (*crate_build(Path("."), sys.argv[2]), *sys.argv[3:])).hex())
    else:
        raise SystemExit("usage: rust_inputs.py <extension-digest|sync-except|crate-digest CRATE FILE...>")
