"""Deterministic standalone repository exporter for `AshishKumar4/rime`.

Materializes a self-contained, Apache-2.0 licensed `AshishKumar4/rime` tree from a Dew checkout
(or from another standalone Rime checkout), keeping all required build, verification, packaging,
and license inputs (`rust/LICENSE` -> `LICENSE`, `rust/packaging/README.standalone.md` ->
`README.md`, `rust/packaging/assets/banner-{light,dark}.svg` -> `docs/assets/`,
`licenses/highs-LICENSE`, `rust-toolchain.toml`, `src/_rime.pyi`, tracked `rust/` sources,
Rime's `tools/` scripts, and `tests/test_rime_packaging.py`).

Always preserves `.git` metadata (normal directory or worktree pointer file), scopes default
pruning strictly to managed export roots, stages writes atomically (never mutating hardlinked
targets), fails closed on traversal/symlink errors, and hashes normalized file modes + contents.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

_ALWAYS_PRESERVED: tuple[str, ...] = (".git",)
_MANAGED_PRUNE_ROOTS: tuple[str, ...] = ("rust", "tools", "licenses", "docs/assets", "src", "tests")
_EXCLUDED_DIR_NAMES = frozenset(
    ("target", ".lake", "dist", ".wheel-build", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
)
_EXCLUDED_SUFFIXES = frozenset((".pyc", ".pyo", ".whl"))

_SINGLE_FILE_MAP: tuple[tuple[str, str], ...] = (
    ("rust/LICENSE", "LICENSE"),
    ("rust/packaging/README.standalone.md", "README.md"),
    ("rust/packaging/assets/banner-light.svg", "docs/assets/banner-light.svg"),
    ("rust/packaging/assets/banner-dark.svg", "docs/assets/banner-dark.svg"),
    ("licenses/highs-LICENSE", "licenses/highs-LICENSE"),
    ("rust-toolchain.toml", "rust-toolchain.toml"),
    ("src/_rime.pyi", "src/_rime.pyi"),
    ("tests/test_highs_archive.py", "tests/test_highs_archive.py"),
    ("tests/test_rime_packaging.py", "tests/test_rime_packaging.py"),
    ("tests/test_smt_audit.py", "tests/test_smt_audit.py"),
    ("tests/test_stage34_codegen.py", "tests/test_stage34_codegen.py"),
)

_RIME_TOOLS: tuple[str, ...] = (
    "aeneas_lean.sh",
    "build_rust.sh",
    "kani.sh",
    "miri.sh",
    "rust_inputs.py",
    "rust_toolchain.sh",
    "sync_tree.py",
    "verus.sh",
)

_EXPLICIT_NON_GIT_RUST_SUBTREES: tuple[str, ...] = (
    "crates",
    "docs",
    "lean",
    "packaging",
    "spock",
    "verus",
)
_EXPLICIT_NON_GIT_RUST_FILES: tuple[str, ...] = ("Cargo.toml", "Cargo.lock", "LICENSE")

_REQUIRED_EXPORTED_PATHS: tuple[str, ...] = (
    "LICENSE",
    "README.md",
    "docs/assets/banner-light.svg",
    "docs/assets/banner-dark.svg",
    "licenses/highs-LICENSE",
    "rust-toolchain.toml",
    "src/_rime.pyi",
    "rust/Cargo.toml",
    "rust/Cargo.lock",
    "rust/verus/TRUST_SURFACE.json",
    "rust/packaging/release.py",
    "rust/packaging/parts.py",
    "rust/packaging/rime/__init__.py",
    "rust/crates/rime-xla/bzlmod/MODULE.bazel",
    "rust/crates/rime-xla/bzlmod/BUILD.bazel",
    "tests/test_highs_archive.py",
    "tests/test_rime_packaging.py",
    "tests/test_smt_audit.py",
    "tests/test_stage34_codegen.py",
    *(f"tools/{name}" for name in _RIME_TOOLS),
)

_FORBIDDEN_EXPORTED_PREFIXES: tuple[str, ...] = ("src/dew", "dewops", "ops")


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _normalize_rel(raw: str) -> str:
    cleaned = raw.strip().strip("/")
    if not cleaned:
        raise ValueError(f"empty relative path in --preserve-extra: {raw!r}")
    parts = Path(cleaned).parts
    if any(p in ("", ".", "..") for p in parts) or Path(cleaned).is_absolute():
        raise ValueError(f"unsafe relative path in --preserve-extra: {raw!r}")
    return "/".join(parts)


def _is_under_any(rel: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if rel == prefix or rel.startswith(prefix + "/"):
            return True
    return False


def _paths_overlap(a: str, b: str) -> bool:
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _verify_real_source_file(source_root: Path, rel_posix: str) -> Path:
    """Walks every path component under `source_root` and rejects any symlink ancestor or leaf."""
    cur = source_root
    for part in Path(rel_posix).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"source path traverses symlink: {cur}")
    if not cur.is_file():
        raise FileNotFoundError(f"required source file missing: {cur}")
    return cur


def _collect_git_tracked_rust(source_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(source_root), "ls-files", "-z", "--", "rust"],
        capture_output=True,
        check=True,
    )
    rels: list[str] = []
    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8")
        parts = Path(rel).parts
        if any(p in _EXCLUDED_DIR_NAMES for p in parts):
            continue
        if Path(rel).suffix in _EXCLUDED_SUFFIXES:
            continue
        rels.append(rel)
    if not rels:
        raise RuntimeError(f"git ls-files returned zero tracked files under {source_root / 'rust'}")
    return rels


def _collect_non_git_rust(source_root: Path) -> list[str]:
    rust_root = source_root / "rust"
    rels: list[str] = []
    for fname in _EXPLICIT_NON_GIT_RUST_FILES:
        src = rust_root / fname
        if not src.is_file() or src.is_symlink():
            raise FileNotFoundError(f"required rust/{fname} missing or symlink: {src}")
        rels.append(f"rust/{fname}")
    for subtree in _EXPLICIT_NON_GIT_RUST_SUBTREES:
        sub_root = rust_root / subtree
        if not sub_root.exists():
            raise FileNotFoundError(f"required rust/{subtree} directory missing: {sub_root}")
        if not sub_root.is_dir() or sub_root.is_symlink():
            raise ValueError(f"expected real directory at {sub_root}")
        sub_files = 0
        for dirpath, dirnames, filenames in os.walk(
            sub_root, followlinks=False, onerror=_raise_walk_error
        ):
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in _EXCLUDED_DIR_NAMES:
                    continue
                d_path = Path(dirpath) / d
                if d_path.is_symlink():
                    raise ValueError(f"unexpected symlink directory in rust/ tree: {d_path}")
                kept_dirs.append(d)
            dirnames[:] = kept_dirs
            for fname in sorted(filenames):
                src = Path(dirpath) / fname
                if src.suffix in _EXCLUDED_SUFFIXES:
                    continue
                if src.is_symlink():
                    raise ValueError(f"unexpected symlink file in rust/ tree: {src}")
                rels.append(src.relative_to(source_root).as_posix())
                sub_files += 1
        if sub_files == 0:
            raise FileNotFoundError(f"required rust/{subtree} directory contains no files: {sub_root}")
    return rels


def _verify_workspace_crates_present(source_root: Path, collected: dict[str, Path]) -> None:
    cargo_toml = source_root / "rust" / "Cargo.toml"
    data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
    members = data.get("workspace", {}).get("members", ())
    if not isinstance(members, list) or not members:
        raise ValueError(f"missing [workspace].members in {cargo_toml}")
    for member in members:
        manifest_rel = f"rust/{member}/Cargo.toml"
        src_prefix = f"rust/{member}/src/"
        if manifest_rel not in collected:
            raise FileNotFoundError(
                f"workspace member manifest missing from export inventory: {manifest_rel}"
            )
        if not any(rel.startswith(src_prefix) for rel in collected):
            raise FileNotFoundError(f"workspace member src/ missing from export inventory: {src_prefix}")
        # Verify source files on disk are readable before touching dest.
        src_dir = source_root / "rust" / member / "src"
        for _, _, _ in os.walk(src_dir, followlinks=False, onerror=_raise_walk_error):
            pass


def _collect_source_files(source_root: Path) -> list[tuple[Path, str]]:
    """Returns sorted `(src_path, dst_rel_posix)` pairs for the standalone export."""
    pairs: dict[str, Path] = {}
    for src_rel, dst_rel in _SINGLE_FILE_MAP:
        pairs[dst_rel] = _verify_real_source_file(source_root, src_rel)

    for tool_name in _RIME_TOOLS:
        rel = f"tools/{tool_name}"
        pairs[rel] = _verify_real_source_file(source_root, rel)

    rust_root = source_root / "rust"
    if not rust_root.is_dir() or rust_root.is_symlink():
        raise FileNotFoundError(f"required rust/ workspace missing or symlink: {rust_root}")

    rust_rels = (
        _collect_git_tracked_rust(source_root)
        if (source_root / ".git").exists()
        else _collect_non_git_rust(source_root)
    )
    for rel in rust_rels:
        src = _verify_real_source_file(source_root, rel)
        with src.open("rb") as fh:
            fh.read(1)
        pairs[rel] = src

    _verify_workspace_crates_present(source_root, pairs)
    return [(pairs[dst], dst) for dst in sorted(pairs)]


def _ensure_real_parent_dirs(dest: Path, rel_posix: str) -> Path:
    cur = dest
    parts = Path(rel_posix).parts
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
            cur.unlink()
        cur.mkdir(exist_ok=True)
    return cur / parts[-1]


def _atomic_copy_if_changed(src: Path, dest: Path, dst_rel: str) -> bool:
    dst = _ensure_real_parent_dirs(dest, dst_rel)
    src_bytes = src.read_bytes()
    src_exec = bool(src.stat().st_mode & stat.S_IXUSR)
    target_mode = 0o755 if src_exec else 0o644

    if dst.is_symlink():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    elif dst.is_file():
        st = dst.lstat()
        mode_ok = (st.st_mode & 0o777) == target_mode if os.name == "posix" else True
        if st.st_nlink == 1 and mode_ok and dst.read_bytes() == src_bytes:
            return False

    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(src_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def _prune_stale(
    dest: Path,
    expected_files: set[str],
    preserved: tuple[str, ...],
    *,
    prune_unmanaged: bool,
) -> int:
    removed = 0
    for dirpath, dirnames, filenames in os.walk(
        dest, topdown=True, followlinks=False, onerror=_raise_walk_error
    ):
        cur = Path(dirpath)
        rel_dir = "" if cur == dest else cur.relative_to(dest).as_posix()
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            d_rel = f"{rel_dir}/{d}" if rel_dir else d
            if _is_under_any(d_rel, preserved):
                continue
            d_path = cur / d
            if d_path.is_symlink():
                if prune_unmanaged or _is_under_any(d_rel, _MANAGED_PRUNE_ROOTS):
                    d_path.unlink()
                    removed += 1
                continue
            if prune_unmanaged or _is_under_any(d_rel, _MANAGED_PRUNE_ROOTS) or any(
                m.startswith(d_rel + "/") for m in _MANAGED_PRUNE_ROOTS
            ):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            f_rel = f"{rel_dir}/{fname}" if rel_dir else fname
            if _is_under_any(f_rel, preserved) or f_rel in expected_files:
                continue
            if prune_unmanaged or _is_under_any(f_rel, _MANAGED_PRUNE_ROOTS):
                (cur / fname).unlink()
                removed += 1

    for dirpath, _, _ in os.walk(dest, topdown=False, followlinks=False, onerror=_raise_walk_error):
        cur = Path(dirpath)
        if cur == dest:
            continue
        rel_dir = cur.relative_to(dest).as_posix()
        if _is_under_any(rel_dir, preserved):
            continue
        if not (prune_unmanaged or _is_under_any(rel_dir, _MANAGED_PRUNE_ROOTS)):
            continue
        try:
            next(cur.iterdir())
        except StopIteration:
            cur.rmdir()
    return removed


def verify_standalone_tree(dest: Path, expected_files: set[str]) -> str:
    """Checks completeness, Apache-2.0 LICENSE, and absence of Dew-private trees; returns a
    SHA-256 digest over every exported file's normalized mode (`100755`/`100644`), path, and bytes."""
    for rel in _REQUIRED_EXPORTED_PATHS:
        p = dest / rel
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"exported standalone tree missing required file: {p}")
    lic_text = (dest / "LICENSE").read_text(encoding="utf-8", errors="replace")
    if "Apache License" not in lic_text or "Version 2.0" not in lic_text:
        raise ValueError(f"exported LICENSE is not Apache-2.0: {dest / 'LICENSE'}")
    for forbidden in _FORBIDDEN_EXPORTED_PREFIXES:
        if (dest / forbidden).exists() or (dest / forbidden).is_symlink():
            raise ValueError(f"Dew-only path leaked into standalone export: {dest / forbidden}")

    h = hashlib.sha256()
    for rel in sorted(expected_files):
        p = dest / rel
        mode = "100755" if (p.lstat().st_mode & stat.S_IXUSR) else "100644"
        data = p.read_bytes()
        h.update(f"{mode} {rel}\0".encode("utf-8") + hashlib.sha256(data).digest())
    return h.hexdigest()


def export_standalone(
    source_root: Path,
    dest: Path,
    *,
    preserve_extra: tuple[str, ...] = (),
    prune_unmanaged: bool = False,
) -> tuple[int, int, str]:
    if dest.is_symlink():
        raise ValueError(f"--dest must not be a symlink: {dest}")
    src_resolved = source_root.resolve()
    dst_resolved = dest.resolve()
    if (
        dst_resolved == src_resolved
        or dst_resolved.is_relative_to(src_resolved)
        or src_resolved.is_relative_to(dst_resolved)
    ):
        raise ValueError(f"--dest ({dst_resolved}) must not overlap --source-root ({src_resolved})")

    preserved = tuple(dict.fromkeys((*_ALWAYS_PRESERVED, *(_normalize_rel(p) for p in preserve_extra))))
    pairs = _collect_source_files(src_resolved)
    expected = {dst_rel for _, dst_rel in pairs}
    for dst_rel in expected:
        if any(_paths_overlap(dst_rel, p) for p in preserved):
            raise ValueError(f"exported path {dst_rel!r} conflicts with preserved paths {preserved!r}")

    dst_resolved.mkdir(parents=True, exist_ok=True)
    written = 0
    for src, dst_rel in pairs:
        if _atomic_copy_if_changed(src, dst_resolved, dst_rel):
            written += 1
    pruned = _prune_stale(dst_resolved, expected, preserved, prune_unmanaged=prune_unmanaged)
    digest = verify_standalone_tree(dst_resolved, expected)
    return written, pruned, digest


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Export standalone AshishKumar4/rime repository tree.")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument(
        "--preserve-extra",
        type=str,
        default="",
        help="Comma-separated extra relative paths in --dest to preserve (`.git` is always preserved).",
    )
    parser.add_argument(
        "--prune-unmanaged",
        action="store_true",
        help=(
            "Also delete stale paths outside managed export roots "
            "(still preserving `.git` and --preserve-extra)."
        ),
    )
    args = parser.parse_args(argv)
    preserve = tuple(p.strip() for p in args.preserve_extra.split(",") if p.strip())
    written, pruned, digest = export_standalone(
        args.source_root,
        args.dest,
        preserve_extra=preserve,
        prune_unmanaged=args.prune_unmanaged,
    )
    sys.stdout.write(f"written={written}\npruned={pruned}\ndigest={digest}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
