"""Workspace inputs shared by the native extension and wheel builders."""

from __future__ import annotations

import re
import tomllib
from functools import cache
from pathlib import Path

FULL = "RIME_SOURCE_DIGEST"
ALGEBRA = "RIME_ALGEBRA_SOURCE_DIGEST"


class Inventory:
    def __init__(self, repo: Path):
        self.repo = repo
        self.crates: dict[str, Path] = {}
        self.manifests: dict[str, dict] = {}
        for path in sorted((repo / "rust/crates").glob("*/Cargo.toml")):
            crate = tomllib.loads(path.read_text(encoding="utf-8"))
            if "package" in crate:
                name = crate["package"]["name"]
                self.crates[name] = path.parent
                self.manifests[name] = crate

        py_dir = self.crates["rime-py"] / "src"
        self.files = {path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8") for path in sorted(py_dir.rglob("*.rs"))}
        self.root = next(path for path in self.files if path.endswith("src/lib.rs"))
        self.modules = {Path(path).parent.name if Path(path).name == "mod.rs" else Path(path).stem: path for path in self.files}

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

    @cache
    def taken_from(self, path: str) -> frozenset[str]:
        """The workspace crates that a `rime-py` file names something of."""
        return frozenset(crate for crate in self.crates if crate != "rime-py"
                         and re.search(rf"\b{crate.replace('-', '_')}::", self.files[path]))

    def dependencies(self, roots: set[str]) -> set[str]:
        used = set(roots)
        left = list(used)
        while left:
            manifest = self.manifests[left.pop()]
            for table in (manifest, *manifest.get("target", {}).values()):
                for kind in ("dependencies", "build-dependencies"):
                    for key, spec in table.get(kind, {}).items():
                        dep = spec.get("package", key) if isinstance(spec, dict) else key
                        if dep in self.crates and dep not in used:
                            left.append(dep)
                            used.add(dep)
        return used

    def files_for_crate(self, crate: str) -> list[Path]:
        directory = self.crates[crate]
        return sorted(
            path for path in directory.rglob("*")
            if path.is_file() and {"target", "__pycache__"}.isdisjoint(path.relative_to(directory).parts)
        )

    def relative(self, path: Path) -> str:
        if path == Path(__file__).resolve():
            return "rust/packaging/sources.py"
        return path.relative_to(self.repo).as_posix()

    def inputs(self) -> dict[str, set[Path]]:
        shared = {self.repo / name for name in ("rust/Cargo.toml", "rust/Cargo.lock", "rust-toolchain.toml")}
        inventory = Path(__file__).resolve()
        shared.add(inventory)
        full = self.dependencies({"rime-py"})
        # Cargo declares the algebra dependency roots. Select extension
        # modules backed entirely by that graph, including shared helpers.
        roots = self.manifests["rime-py"]["package"]["metadata"]["rime"]["algebra"]
        algebra = self.dependencies(set(roots))
        py = self.crates["rime-py"]
        algebra_files = {
            self.repo / path for path in self.files
            if all(self.taken_from(part) <= algebra for part in self.closure(path))
        }
        algebra_files.update((py / "Cargo.toml", py / "build.rs"))
        return {
            FULL: shared.union(*(self.files_for_crate(crate) for crate in full)),
            ALGEBRA: shared.union(algebra_files, *(self.files_for_crate(crate) for crate in algebra)),
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    inventory = Inventory(root)
    for crate in sorted(inventory.dependencies({"rime-py"})):
        print("watch", inventory.crates[crate].relative_to(root).as_posix())
    for name, paths in inventory.inputs().items():
        for path in sorted(paths):
            print(name, inventory.relative(path))
