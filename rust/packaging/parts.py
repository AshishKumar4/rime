"""Which sources each exported name of `rime` rests on: `rime/parts.json`, a digest of them for every public name.

A name is a function, class or constant `rime._rime` has at run time (and so `rime`). Its digest covers the `rime-py`
file that defines it, for a class every file with methods of it too, and every `rime-py` file those reach through
`crate::`, `super::` or `mod`; each workspace crate those files use, with its workspace dependencies, whole; the external
crates behind them as `Cargo.lock` pins them; `rust-toolchain.toml`; and the workspace manifest, profiles included.
Where a name's file cannot be told, every `rime-py` file is its. `librime_xla.so`, where a wheel has it, has the digest
of its crate's by the same rules.

The workspace's own version is left out of the manifests and locks that state it, so that a release's
bump alone moves no digest, but for a crate that reads its version (`CARGO_PKG_VERSION`) and the names of a `rime-py` file that does. A constant that `rime-py`'s
build script makes of the sources (`cargo:rustc-env`), as `RIME_SOURCE_DIGEST`, rests on all of them as they are.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from functools import cache
from pathlib import Path

_READS_VERSION = "CARGO_PKG_VERSION"


def _base_name(base: ast.expr) -> str | None:
    if isinstance(base, ast.Subscript):
        base = base.value
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return None


def runtime_names(stub_text: str) -> list[str]:
    """The public functions, classes and constants `rime._rime` has at run time, as its stub declares them: not the
    type-only declarations (`TypedDict`, `Protocol`, their subclasses, type aliases)."""
    body = ast.parse(stub_text).body
    type_only: set[str] = {"TypedDict", "Protocol"}
    classes = [node for node in body if isinstance(node, ast.ClassDef)]
    changed = True
    while changed:
        changed = False
        for node in classes:
            if node.name not in type_only and any(_base_name(base) in type_only for base in node.bases):
                type_only.add(node.name)
                changed = True
    names: set[str] = set()
    for node in body:
        if isinstance(node, ast.ClassDef) and node.name not in type_only:
            names.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return sorted(name for name in names if not name.startswith("_"))


class _Sources:
    """The workspace as `table` reads it, each crate's and each closure's digest worked out once."""

    def __init__(self, repo: Path):
        self.repo = repo
        rust = repo / "rust"
        manifest = tomllib.loads((rust / "Cargo.toml").read_text(encoding="utf-8"))
        self.version = manifest["workspace"]["package"]["version"]
        self.crates: dict[str, Path] = {}
        self.manifests: dict[str, dict] = {}
        for path in sorted((rust / "crates").glob("*/Cargo.toml")):
            crate = tomllib.loads(path.read_text(encoding="utf-8"))
            if "package" in crate:
                self.crates[crate["package"]["name"]] = path.parent
                self.manifests[crate["package"]["name"]] = crate
        py_dir = self.crates["rime-py"] / "src"
        self.files = {path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8") for path in sorted(py_dir.rglob("*.rs"))}
        self.members = set(self.crates)
        self.root = next(path for path in self.files if path.endswith("src/lib.rs"))
        self.modules = {Path(path).parent.name if Path(path).name == "mod.rs" else Path(path).stem: path for path in self.files}
        self.lock = self._lock((rust / "Cargo.lock").read_text(encoding="utf-8"))
        cuda_lock = rust / "crates" / "rime-pjrt-cuda" / "Cargo.lock"
        if cuda_lock.is_file():
            for pkg_name, entries in self._lock(cuda_lock.read_text(encoding="utf-8")).items():
                existing = self.lock.setdefault(pkg_name, [])
                for entry in entries:
                    if entry not in existing:
                        existing.append(entry)
        self.shared = self._text(rust / "Cargo.toml") + self._text(repo / "rust-toolchain.toml")
        build = self.crates["rime-py"] / "build.rs"
        self.built = set(re.findall(r"cargo:rustc-env=(\w+)=", build.read_text(encoding="utf-8"))) if build.exists() else set()

    def _text(self, path: Path) -> bytes:
        """A file's bytes, but where a release's bump writes the workspace's version, in a manifest's or a lock's
        workspace crates' version field, a placeholder."""
        data = path.read_bytes()
        quoted = re.escape(self.version)
        if path.name == "Cargo.toml":
            data = re.sub(rf'(\bversion\s*=\s*)"{quoted}"'.encode(), rb'\1"@version@"', data)
        elif path.name == "Cargo.lock":
            members = "|".join(re.escape(member) for member in sorted(self.members))
            data = re.sub(rf'(name = "(?:{members})"\r?\nversion = )"{quoted}"'.encode(), rb'\1"@version@"', data)
        return f"{path.relative_to(self.repo).as_posix()}\0".encode() + data + b"\0"

    @staticmethod
    def _lock(text: str) -> dict[str, list[tuple[str, list[str]]]]:
        packages: dict[str, list[tuple[str, list[str]]]] = {}
        for package in tomllib.loads(text).get("package", []):
            entry = json.dumps({k: v for k, v in package.items() if k != "dependencies"}, sort_keys=True)
            deps = [dep.split(" ")[0] for dep in package.get("dependencies", [])]
            packages.setdefault(package["name"], []).append((entry, deps))
        return packages

    def _depends(self, crate: str) -> set[str]:
        manifest = self.manifests[crate]
        tables = [manifest.get(key, {}) for key in ("dependencies", "build-dependencies")]
        tables += [table.get(key, {}) for table in manifest.get("target", {}).values() for key in ("dependencies", "build-dependencies")]
        return {name for table in tables for name in table} & (set(self.crates) - {"rime-py"})

    @cache
    def crate(self, crate: str) -> bytes:
        """A workspace crate's files, all but its build's output, and its version where it reads it."""
        directory = self.crates[crate]
        files = sorted(path for path in directory.rglob("*") if path.is_file() and "target" not in path.relative_to(directory).parts)
        data = b"".join(self._text(path) for path in files)
        if any(_READS_VERSION in path.read_text(encoding="utf-8", errors="replace") for path in files if path.suffix == ".rs"):
            data += f"{crate} reads its version {self.version}\0".encode()
        return data

    @cache
    def closure(self, start: str) -> frozenset[str]:
        """`start` and every `rime-py` file it reaches through `crate::`, `super::` or `mod`."""
        seen, left = set(), [start]
        while left:
            path = left.pop()
            if path in seen:
                continue
            seen.add(path)
            text = self.files[path]
            # `crate::a`, `super::a`, and each first name of `crate::{a, b::c}`.
            paths = re.findall(r"\b(crate|super)::(?:(\w+)|\{([^}]*)\})", text)
            named = [(root, one) for root, one, _ in paths if one]
            named += [(root, part.strip().split("::")[0]) for root, _, group in paths if group for part in group.split(",") if part.strip()]
            used = {name for _, name in named} | set(re.findall(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", text, re.M))
            left.extend(self.modules[module] for module in used if module in self.modules)
            # What `crate::` names that is no module of its own is the crate root's.
            if any(root == "crate" and name not in self.modules for root, name in named):
                left.append(self.root)
        return frozenset(seen)

    def digest(self, reached: frozenset[str], own: str | None, roots: frozenset[str]) -> str:
        """The digest of `reached` `rime-py` files (none for the library), the workspace crates they and `roots` use,
        with those crates' workspace dependencies, and the external crates behind them."""
        others = set(self.crates) - {"rime-py"}
        used = set(roots) | {crate for crate in others for path in reached if re.search(rf"\b{crate.replace('-', '_')}::", self.files[path])}
        left = list(used)
        while left:
            for dep in self._depends(left.pop()) - used:
                used.add(dep)
                left.append(dep)
        digest = hashlib.sha256(self.shared)
        for crate in sorted(used):
            digest.update(self.crate(crate))
        if reached:
            py = self.crates["rime-py"]
            digest.update(self._text(py / "Cargo.toml"))
            if (py / "build.rs").exists():
                digest.update(self._text(py / "build.rs"))
            for path in sorted(reached):
                digest.update(f"{path}\0{self.files[path]}\0".encode())
            if own and _READS_VERSION in self.files[own]:
                digest.update(f"rime-py reads its version {self.version}\0".encode())
        # External crates, as far as they reach, but not through workspace crates the name does not use.
        apart, seen, left, entries = others - used, set(), list(used | ({"rime-py"} if reached else set())), []
        while left:
            name = left.pop()
            if name in seen or name in apart or name not in self.lock:
                continue
            seen.add(name)
            for entry, deps in self.lock[name]:
                if name not in self.crates:
                    entries.append(entry)
                left.extend(deps)
        for entry in sorted(entries):
            digest.update(entry.encode() + b"\0")
        return digest.hexdigest()

    def defining(self, name: str) -> tuple[str | None, str | None]:
        """The `rime-py` file that defines `name` for Python, where one alone does, and the Rust type it is, if a
        class."""
        quoted = re.escape(name)
        classes = [rf'#\[pyclass\([^\]]*\bname\s*=\s*"{quoted}"[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*pub\s+(?:struct|enum)\s+(\w+)',
                   rf'#\[pyclass[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*pub\s+(?:struct|enum)\s+({quoted})\b']
        for pattern in classes:
            found = {(path, match.group(1)) for path, text in self.files.items() for match in re.finditer(pattern, text)}
            if len(found) == 1:
                return found.pop()
        others = [rf'name\s*=\s*"{quoted}"', rf'\.add\(\s*"{quoted}"', rf'#\[pyfunction\][^;{{]*?\bfn\s+{quoted}\s*[<(]']
        found = {path for path, text in self.files.items() for pattern in others if re.search(pattern, text, re.S)}
        return (found.pop() if len(found) == 1 else None), None


    def everything(self) -> str:
        """The digest of every file of the workspace's crates and its lock as they are, versions and all."""
        rust = self.repo / "rust"
        digest = hashlib.sha256((rust / "Cargo.toml").read_bytes() + (rust / "Cargo.lock").read_bytes())
        digest.update((self.repo / "rust-toolchain.toml").read_bytes())
        for crate in sorted(self.crates):
            directory = self.crates[crate]
            for path in sorted(p for p in directory.rglob("*") if p.is_file() and "target" not in p.relative_to(directory).parts):
                digest.update(f"{path.relative_to(self.repo).as_posix()}\0".encode() + path.read_bytes() + b"\0")
        return digest.hexdigest()


def _named(repo: Path, digest: str) -> str:
    """A name's digest: every name passes through the package's own module, which takes it from `_rime`."""
    package = repo / "rust" / "packaging" / "rime" / "__init__.py"
    return hashlib.sha256(package.read_bytes() + b"\0" + digest.encode()).hexdigest()


def table(repo: Path, *, library: bool = True, pjrt_cuda: bool = True) -> dict:
    """`rime/parts.json`: the digest of every public name's sources, and of `librime_xla.so` /
    `librime_pjrt_cuda.so` where the wheel bundles them."""
    sources = _Sources(repo)
    names = {}
    for name in runtime_names((repo / "src" / "_rime.pyi").read_text(encoding="utf-8")):
        if name in sources.built:
            names[name] = _named(repo, sources.everything())
            continue
        own, rust_type = sources.defining(name)
        starts = {own} if own else set(sources.files)
        if rust_type:
            methods = rf"#\[pymethods\]\s*(?:#\[[^\]]*\]\s*)*impl\s+{re.escape(rust_type)}\b"
            starts |= {path for path, text in sources.files.items() if re.search(methods, text)}
        reached = frozenset().union(*(sources.closure(start) for start in starts))
        names[name] = _named(repo, sources.digest(reached, own, frozenset()))
    files: dict[str, str] = {}
    if library:
        files["librime_xla.so"] = sources.digest(frozenset(), None, frozenset({"rime-xla"}))
    if pjrt_cuda:
        cuda_digest = sources.digest(frozenset(), None, frozenset({"rime-pjrt-cuda"}))
        plugin_py = repo / "rust" / "packaging" / "rime" / "_pjrt_cuda.py"
        if plugin_py.is_file():
            cuda_digest = hashlib.sha256(
                plugin_py.read_bytes() + b"\0" + cuda_digest.encode()
            ).hexdigest()
        files["librime_pjrt_cuda.so"] = cuda_digest
    return {"format": 1, "names": names, "files": files}


def table_bytes(
    repo: Path,
    *,
    library: bytes | None,
    prebuilt_library: bool,
    pjrt_cuda: bytes | None = None,
    prebuilt_pjrt_cuda: bool = False,
    extension: bytes | None,
) -> bytes:
    """`rime/parts.json` of a wheel with `library` (`librime_xla.so`) and `pjrt_cuda`
    (`librime_pjrt_cuda.so`). A binary built elsewhere has no sources to tell: its digest is its
    bytes', for every name where it is the extension."""
    found = table(repo, library=library is not None, pjrt_cuda=pjrt_cuda is not None)
    if extension is not None:
        found["names"] = dict.fromkeys(found["names"], _named(repo, hashlib.sha256(extension).hexdigest()))
    if library is not None and prebuilt_library:
        found["files"]["librime_xla.so"] = hashlib.sha256(library).hexdigest()
    if pjrt_cuda is not None and prebuilt_pjrt_cuda:
        found["files"]["librime_pjrt_cuda.so"] = hashlib.sha256(pjrt_cuda).hexdigest()
    return (json.dumps(found, sort_keys=True, separators=(",", ":")) + "\n").encode()
