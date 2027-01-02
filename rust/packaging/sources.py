"""Workspace inputs shared by the native extension and wheel builders."""

from __future__ import annotations

import tomllib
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
        algebra = self.dependencies({"rime-algebra", "rime-highs"})
        py = self.crates["rime-py"]
        algebra_files = {py / "src" / f"{name}.rs" for name in (
            "algebra_py", "algebra_proofs_py", "canon_py", "digests", "errors", "native_algebra_py",
            "remat_py", "sharding_py", "facts_py", "online_cal_py", "stated_py",
        )}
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
