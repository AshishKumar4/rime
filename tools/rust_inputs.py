"""Canonical input sets for Rime's native Rust extension build (`tools/build_rust.sh`).

Provides the single source of truth for:
- `extension-digest`: SHA-256 digest over every file affecting `_rime.abi3.so` (pruning
  `rust/target` and `rust/lean` before descent).
- `sync-except`: top-level subdirectories under `rust/` excluded when syncing sources into the
  build cache via `tools/sync_tree.py`.
- `crate-digest`: SHA-256 digest over every file of one crate's own build and the settings Cargo builds it
  under here, which its Lean extraction (`tools/aeneas_lean.sh`) and its passes under Kani and Miri are kept by. A
  release's bump of the workspace's version moves it only where a file of the build reads that version.
- `auditor-digest`: the same of what audits a PTX kernel, which the audits a run passed are kept by.
- `lock-digest`: SHA-256 digest of lockfiles but for the version of the workspace's own crates, which CI's caches of
  toolchains and downloaded crates are kept by.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import tomllib
from collections.abc import Iterable, Iterator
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
    depends on or names a file of (`UNBUILT` aside), every file one of them names by its path (`#[path]`, `include!`)
    wherever it is, the workspace's manifest and lock, and the toolchain."""
    held = {tomllib.loads(path.read_text())["package"]["name"]: path.parent
            for path in sorted((root / RUST_ROOT / "crates").glob("*/Cargo.toml"))}
    parts: dict[str, list[str]] = {}
    named, left = set(), [crate]
    while left:
        if (name := left.pop()) in parts:
            continue
        parts[name] = [path.relative_to(root).as_posix() for path in sorted(held[name].iterdir())
                       if path.name not in UNBUILT]
        manifest = tomllib.loads((held[name] / "Cargo.toml").read_text())
        for table in (manifest, *manifest.get("target", {}).values()):
            for kind in ("dependencies", "build-dependencies"):
                left += [each.get("package", key) if isinstance(each, dict) else key
                         for key, each in table.get(kind, {}).items()
                         if (each.get("package", key) if isinstance(each, dict) else key) in held]
        unread = [path for path in iter_files(root, tuple(parts[name])) if path.suffix == ".rs"]
        while unread:
            path = unread.pop()
            for there in re.findall(r'"([^"\n]*/[^"\n]*\.\w+)"', path.read_text()):
                for base in (path.parent, held[name]):
                    file = Path(os.path.normpath(base / there.lstrip("/")))
                    if file not in named and file.is_file():
                        named.add(file)
                        unread += [file] if file.suffix == ".rs" else []
                        left += [other for other, place in held.items() if file.is_relative_to(place)]
    return (*(part for name in sorted(parts) for part in parts[name]), *sorted(os.path.relpath(file, root) for file in named),
            f"{RUST_ROOT}/Cargo.toml", f"{RUST_ROOT}/Cargo.lock", "rust-toolchain.toml")


def auditor_build(root: Path) -> tuple[str, ...]:
    """What an audit of a PTX kernel depends on beside that kernel: `rime-ptx`'s build without the modules its `codegen`
    leaves out under `cfg(rime_auditor)`, as CI compiles it to prove."""
    codegen = root / RUST_ROOT / "crates/rime-ptx/src/codegen"
    emitters = {codegen / name for name in re.findall(r"^#\[cfg\(not\((?:any\(miri, )?rime_auditor\)?\)\)\]\n(?:pub )?mod (\w+);",
                                                      (codegen / "mod.rs").read_text(), re.MULTILINE)}
    return tuple(path.relative_to(root).as_posix() for path in iter_files(root, crate_build(root, "rime-ptx"))
                 if emitters.isdisjoint((path.with_suffix(""), *path.parents)))


UNBUILT = ("tests", "benches", "examples", "target")
"""A crate's directories that no build of its library reads."""


def cargo_settings(directory: Path) -> Iterator[tuple[str, bytes]]:
    """What Cargo builds the crate at `directory` under beside its files: the variables it and rustc read, but where
    they keep things, and each configuration file it merges, from that directory up and its home."""
    for name, value in sorted(os.environ.items()):
        if re.fullmatch(r"(?:RUST|MIRI)FLAGS|RUSTC\w*|RUSTUP_TOOLCHAIN|CARGO_(?!HOME$|TARGET_DIR$|TERM_|NET_)\w+", name):
            yield name, value.encode()
    home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    for held in dict.fromkeys((*(up / ".cargo" for up in (directory, *directory.parents)), home)):
        for name in ("config", "config.toml"):
            if (held / name).is_file():
                yield name, (held / name).read_bytes()


READS_VERSION = "CARGO_PKG_VERSION"


def versionless(name: str, data: bytes, version: str, members: Iterable[str]) -> bytes:
    """The bytes of the file called `name`, but where a release's bump writes the workspace's `version` a placeholder: in
    `[workspace.package]` of its manifest, and in a lock's entries of the workspace's `members`, which have no source."""
    quoted = re.escape(version)
    if name == "Cargo.toml":
        return re.sub(rf'(^\[workspace\.package\]\n(?:[^\[\n].*\n|\n)*?version\s*=\s*)"{quoted}"'.encode(), rb'\1"@version@"', data, flags=re.M)
    if name == "Cargo.lock":
        named = "|".join(re.escape(member) for member in sorted(members))
        return re.sub(rf'^(name = "(?:{named})"\nversion = )"{quoted}"$(?!\nsource)'.encode(), rb'\1"@version@"', data, flags=re.M)
    return data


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


def workspace(root: Path) -> tuple[str, set[str]]:
    """The workspace's version, and the names of the crates that have it."""
    manifest = tomllib.loads((root / RUST_ROOT / "Cargo.toml").read_text())
    crates = [tomllib.loads(path.read_text())["package"] for path in (root / RUST_ROOT / "crates").glob("*/Cargo.toml")]
    return manifest["workspace"]["package"]["version"], {crate["name"] for crate in crates if crate.get("version") == {"workspace": True}}


def built_digest(paths: tuple[str, ...], crate: str) -> str:
    """The digest of `paths`, of the workspace's version where one of them reads it, and of the settings Cargo builds
    `crate` under."""
    built, root = hashlib.sha256(), Path(".")
    version, members = workspace(root)
    reads = False
    for path in iter_files(root, paths):
        data = versionless(path.name, path.read_bytes(), version, members)
        reads |= path.suffix == ".rs" and READS_VERSION.encode() in data
        built.update(f"{path.as_posix()}\0{len(data)}\0".encode() + data)
    if reads:
        built.update(f"version\0{version}\0".encode())
    for setting, value in cargo_settings(Path(RUST_ROOT, "crates", crate).resolve()):
        built.update(f"{setting}\0{len(value)}\0".encode() + value)
    return built.hexdigest()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extension-digest":
        print(extension_digest(Path(".")).hex())
    elif cmd == "sync-except":
        print("\n".join(CARGO_EXCLUDED_SUBDIRS))
    elif cmd == "crate-digest" and len(sys.argv) > 2:
        print(built_digest((*crate_build(Path("."), sys.argv[2]), *sys.argv[3:]), sys.argv[2]))
    elif cmd == "auditor-digest":
        print(built_digest(auditor_build(Path(".")), "rime-ptx"))
    elif cmd == "lock-digest" and len(sys.argv) > 2:
        locks = (versionless("Cargo.lock", Path(lock).read_bytes(), *workspace(Path("."))) for lock in sys.argv[2:])
        print(hashlib.sha256(b"\0".join(locks)).hexdigest())
    else:
        raise SystemExit("usage: rust_inputs.py <extension-digest|sync-except|crate-digest CRATE FILE...|auditor-digest|lock-digest LOCK...>")
