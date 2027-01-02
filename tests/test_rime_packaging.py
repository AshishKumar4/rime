"""What moves the digests that name a build: a wheel's parts, and what CI keeps from run to run."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_a_crates_digest_moves_with_what_its_library_is_built_of_and_with_nothing_else(tmp_path: Path) -> None:
    """The digest an extraction is kept by (`tools/rust_inputs.py crate-digest`) moves with the crate, a workspace crate
    it depends on or takes a file of, the lock, a file named beside them, the caller's compiler flags and Cargo's
    configuration; not with any other crate, nor with a test no library names."""
    def written(name: str, text: str) -> None:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    def digest(**flags: str) -> str:
        return subprocess.run([sys.executable, str(ROOT / "tools/rust_inputs.py"), "crate-digest", "top", "args"], cwd=tmp_path,
                              check=True, stdout=subprocess.PIPE, text=True, env={**os.environ, **flags}).stdout

    for name, needs in (("top", 'base = { path = "../base" }\nserde = "1"'), ("base", ""), ("other", ""), ("apart", "")):
        written(f"rust/crates/{name}/Cargo.toml", f'[package]\nname = "{name}"\nversion.workspace = true\n[dependencies]\n{needs}\n')
    moved = {"rust/crates/top/src/lib.rs": True, "rust/crates/base/src/lib.rs": True, "rust/Cargo.lock": True, "args": True,
             "rust/crates/other/src/shared.rs": True, "rust/crates/other/src/lib.rs": True, "rust/.cargo/config.toml": True,
             "rust/crates/top/tests/named.rs": True, "rust/crates/apart/src/lib.rs": False, "rust/crates/top/tests/t.rs": False}
    for name in moved:
        written(name, "first")
    written("rust/Cargo.toml", '[workspace.package]\nversion = "1.0.0"\n')
    written("rust/crates/top/src/taken.rs", '#[path = "../../other/src/shared.rs"]\nmod shared;\n'
            'include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/named.rs"));\n')
    for name, moves in moved.items():
        before = digest()
        written(name, "second")
        assert (digest() != before) == moves, name
    assert len({digest(), digest(RUSTFLAGS="-Copt-level=1"), digest(MIRIFLAGS="-Zmiri-tree-borrows")}) == 3
    assert digest() == digest(CARGO_TERM_COLOR="never")
    # A release's bump, until a file of the build reads the version.
    for reads in (False, True):
        written("rust/crates/base/src/lib.rs", 'env!("CARGO_PKG_VERSION")' if reads else "")
        bumped = []
        for version in ("1.0.0", "1.0.1"):
            written("rust/Cargo.toml", f'[workspace.package]\nversion = "{version}"\n')
            written("rust/Cargo.lock", f'[[package]]\nname = "top"\nversion = "{version}"\n')
            bumped.append(digest())
        assert (bumped[0] != bumped[1]) == reads
    # A dependency's version is another's, and by chance the workspace's.
    pinned = []
    for version in ("1.0.1", "1.0.2"):
        written("rust/Cargo.toml", f'[workspace.package]\nversion = "1.0.1"\n\n[workspace.dependencies]\nserde = {{ version = "{version}" }}\n')
        pinned.append(digest())
    assert pinned[0] != pinned[1]


def test_a_locks_digest_moves_with_the_crates_it_downloads_and_not_with_a_release(tmp_path: Path) -> None:
    """The digest CI's toolchains are kept by (`tools/rust_inputs.py lock-digest`). A crate the workspace downloads, or
    holds with a version of its own, may have the workspace's by chance."""
    for name, version in (("own", ".workspace = true"), ("apart", ' = "1.0.0"')):
        (tmp_path / "rust/crates" / name).mkdir(parents=True)
        (tmp_path / "rust/crates" / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion{version}\n')

    def digest(own: str, apart: str = "1.0.0", serde: str = "1.0.0") -> str:
        (tmp_path / "rust/Cargo.toml").write_text(f'[workspace.package]\nedition = "2024"\nversion = "{own}"\n')
        entries = [("apart", apart, ""), ("own", own, ""), ("own", serde, 'source = "registry"\n'), ("serde", serde, 'source = "registry"\n')]
        (tmp_path / "rust/Cargo.lock").write_text(
            "\n".join(f'[[package]]\nname = "{name}"\nversion = "{version}"\n{source}' for name, version, source in entries))
        return subprocess.run([sys.executable, str(ROOT / "tools/rust_inputs.py"), "lock-digest", "rust/Cargo.lock"], cwd=tmp_path,
                              check=True, stdout=subprocess.PIPE, text=True).stdout

    assert digest("1.0.0") == digest("1.0.1")
    assert len({digest("1.0.0"), digest("1.0.0", apart="1.0.1"), digest("1.0.0", serde="1.0.1")}) == 3


def test_the_auditors_digest_moves_with_an_audit_and_not_with_an_emitter(tmp_path: Path) -> None:
    """The digest a run's audits are kept by (`tools/rust_inputs.py auditor-digest`) moves with each module that
    `cfg(rime_auditor)` builds and each crate it depends on, not with a module that cfg leaves out."""
    codegen = "rust/crates/rime-ptx/src/codegen"
    moved = {f"{codegen}/protocol.rs": True, f"{codegen}/machine/mod.rs": True, "rust/crates/facts/src/lib.rs": True,
             f"{codegen}/rows/norm.rs": False, f"{codegen}/certify.rs": False}
    written = {**dict.fromkeys(moved, "first"), "rust/Cargo.lock": "", "rust/Cargo.toml": '[workspace.package]\nversion = "1.0.0"\n',
               "rust/crates/facts/Cargo.toml": '[package]\nname = "facts"\n',
               "rust/crates/rime-ptx/Cargo.toml": '[package]\nname = "rime-ptx"\n[dependencies]\nfacts = { path = "../facts" }\n',
               f"{codegen}/mod.rs": "mod machine;\npub mod protocol;\n#[cfg(not(rime_auditor))]\npub mod rows;\n"
                                    "#[cfg(not(any(miri, rime_auditor)))]\nmod certify;\n"}
    for name, text in written.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    def digest() -> str:
        return subprocess.run([sys.executable, str(ROOT / "tools/rust_inputs.py"), "auditor-digest"], cwd=tmp_path, check=True,
                              stdout=subprocess.PIPE, text=True).stdout

    for name, moves in moved.items():
        before = digest()
        (tmp_path / name).write_text("second")
        assert (digest() != before) == moves, name


def test_a_version_bump_alone_moves_only_what_reads_the_version(tmp_path: Path) -> None:
    """`rime/parts.json`: bumping the workspace's version, where a release does (its manifest and its locks),
    moves the digests of what reads its version, and no other."""
    sys.path.insert(0, str(ROOT / "rust" / "packaging"))
    import parts

    copied = tmp_path / "repo"
    for rel in (
        "rust-toolchain.toml",
        "src/_rime.pyi",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "rust/packaging/rime/__init__.py",
        "rust/packaging/rime/_pjrt_cuda.py",
    ):
        (copied / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, copied / rel)
    shutil.copytree(ROOT / "rust" / "crates", copied / "rust" / "crates", ignore=shutil.ignore_patterns("target"))
    before = parts.table(copied, library=True)
    manifest = copied / "rust" / "Cargo.toml"
    manifest_text = manifest.read_text(encoding="utf-8")
    version = re.search(r'^\[workspace\.package\][^\[]*?^version = "([^"]+)"', manifest_text, re.M | re.S).group(1)
    quoted = re.escape(version)
    manifest_bumped = re.sub(
        rf'(^\[workspace\.package\][^\[]*?^version\s*=\s*)"{quoted}"', r'\1"99.0.0"', manifest_text, count=1, flags=re.M | re.S
    )
    assert manifest_bumped != manifest_text
    manifest.write_text(manifest_bumped, encoding="utf-8")
    members = "|".join(re.escape(member) for member in sorted(parts._Sources(copied).members))
    member_lock_re = re.compile(rf'(name = "(?:{members})"\r?\nversion = )"{quoted}"')
    for lock in (copied / "rust").rglob("Cargo.lock"):
        lock_text = lock.read_text(encoding="utf-8")
        lock_bumped = member_lock_re.sub(r'\1"99.0.0"', lock_text)
        assert lock_bumped != lock_text, lock
        lock.write_text(lock_bumped, encoding="utf-8")
    after = parts.table(copied, library=True)
    moved = {name for name, digest in before["names"].items() if after["names"][name] != digest}
    assert set(after["names"]) == set(before["names"])
    assert "RIME_CORE_VERSION" in moved
    assert "ResidualCalibrator" not in moved, sorted(moved)
    assert after["files"]["librime_xla.so"] == before["files"]["librime_xla.so"]
    # `rime-pjrt/src/serial.rs` embeds `CARGO_PKG_VERSION`, so the PJRT plugin digest tracks it.
    assert after["files"]["librime_pjrt_cuda.so"] != before["files"]["librime_pjrt_cuda.so"]


def test_a_change_behind_a_name_moves_its_digest(tmp_path: Path) -> None:
    """`rime/parts.json`: a change to what a name's file imports through `crate::`, moves that name's digest, and not
    the library's, which reaches none of it."""
    sys.path.insert(0, str(ROOT / "rust" / "packaging"))
    import parts

    copied = tmp_path / "repo"
    for rel in (
        "rust-toolchain.toml",
        "src/_rime.pyi",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "rust/packaging/rime/__init__.py",
        "rust/packaging/rime/_pjrt_cuda.py",
    ):
        (copied / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, copied / rel)
    shutil.copytree(ROOT / "rust" / "crates", copied / "rust" / "crates", ignore=shutil.ignore_patterns("target"))
    before = parts.table(copied, library=True)
    root = copied / "rust" / "crates" / "rime-py" / "src" / "digests.rs"
    # derive_config_key parses its hashes by parse_hash32, which canon_py.rs takes from `crate::digests`.
    text = root.read_text(encoding="utf-8")
    assert "fn parse_hash32(hex: &str)" in text
    root.write_text(text.replace("fn parse_hash32(hex: &str)", "fn parse_hash32(hex: &str) /* another */", 1), encoding="utf-8")
    after = parts.table(copied, library=True)
    assert after["names"]["derive_config_key"] != before["names"]["derive_config_key"]
    assert after["files"] == before["files"]

    # Exercise the inventory used by the build script and wheel under a
    # source-only dependency change, including modules with no public name.
    compiler, algebra = "RIME_SOURCE_DIGEST", "RIME_ALGEBRA_SOURCE_DIGEST"
    # A binding added after this test was written must enter the same
    # digest as the crate that supplies its computation.
    bindings = copied / "rust/crates/rime-py/src"
    (bindings / "pricing.rs").write_text("use rime_algebra::pricing::ChunkPriceSpec;\n", encoding="utf-8")
    (bindings / "pricing_api.rs").write_text("use crate::pricing::price;\n", encoding="utf-8")
    inventory = parts._Sources(copied)
    for crate, module in [
        ("rime-py", "pricing"), ("rime-py", "pricing_api"),
        ("rime-cute", "lib"), ("rime-fusion", "lib"), ("rime-pjrt", "lib"), ("rime-graph", "lib"),
        ("rime-py", "stated_py"), ("rime-py", "hooks_py"), ("rime-py", "plan_py"),
    ]:
        previous = inventory.generated(compiler), inventory.generated(algebra)
        path = copied / "rust" / "crates" / crate / "src" / f"{module}.rs"
        if crate == "rime-py":
            path = copied / inventory.modules[module]
        path.write_bytes(path.read_bytes() + b"\n")
        assert inventory.generated(compiler) != previous[0]
        assert (inventory.generated(algebra) != previous[1]) == (module in {"stated_py", "pricing", "pricing_api"})


    # Neither a Rust import nor a name convention is needed. An
    # inherited, renamed dependency becomes part of algebra even when
    # it is also reachable via a compiler-only package.
    cargo = copied / "rust/Cargo.toml"
    cargo.write_text(cargo.read_text().replace(
        "[workspace.dependencies]", '[workspace.dependencies]\nlayout = { package = "rime-graph", path = "crates/rime-graph" }'
    ))
    manifest = bindings.parent / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace(
        "[dependencies]", "[dependencies]\nlayout.workspace = true"
    ))
    widened = parts._Sources(copied)
    previous = widened.generated(algebra)
    graph = copied / "rust/crates/rime-graph/src/lib.rs"
    graph.write_bytes(graph.read_bytes() + b"\n")
    assert widened.generated(algebra) != previous


def test_optional_cuda_registration_preserves_import_and_abi_errors(monkeypatch) -> None:
    import importlib.util
    from types import SimpleNamespace

    import pytest

    path = ROOT / "rust/packaging/rime/_pjrt_cuda.py"
    spec = importlib.util.spec_from_file_location("_plugin", path)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    calls = []
    xla = SimpleNamespace(
        register_custom_type_handler=lambda *args: calls.append(args),
        register_custom_call_handler=lambda *args: calls.append(args),
    )
    support = SimpleNamespace(import_from_plugin=lambda *_: None)
    monkeypatch.setitem(sys.modules, "jax._src.lib", SimpleNamespace(xla_client=xla))
    monkeypatch.setitem(sys.modules, "jaxlib", SimpleNamespace(plugin_support=support))
    monkeypatch.setattr(plugin, "find_spec", lambda _: None)
    plugin._wire_ffi_extensions(object())
    assert len(calls) == 2
    calls.clear()
    monkeypatch.setattr(plugin, "find_spec", lambda _: object())
    with pytest.raises(ImportError):
        plugin._wire_ffi_extensions(object())
    assert not calls

    failure = RuntimeError("extension initialization")

    def broken(*args):
        raise failure

    support.import_from_plugin = broken
    with pytest.raises(RuntimeError) as caught:
        plugin._wire_ffi_extensions(object())
    assert caught.value is failure
    assert not calls
