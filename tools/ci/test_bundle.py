#!/usr/bin/env python3
"""Build and enumerate Rust workspace test binaries once, then execute deterministic shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MANIFEST_NAME = "rime-test-manifest.json"
HELPERS = ("RIME_HIGHS_BUILD_SCRIPT",)
"""The variables by which a build script names a file of the target directory that its crate's tests run."""
SECONDS = Path("tools/ci/test_seconds.json")
"""Each test's seconds as a share last ran it, by `test_key`, folded from the runs by `tools/ci/test_seconds.py`: what the
shares are balanced by. Part of the tree, so the shares of a run, and every run of the same tree, divide the tests alike,
and a share passed on it counts for the same tests (tools/ci/plan.py's `credit`)."""
REPORTED = re.compile(r"^test (\S+) \.\.\. (?:ok|FAILED) <([0-9.]+)s>$", re.MULTILINE)
"""A test's line of libtest's `--report-time`: its name and its seconds."""


def parse_test_list(stdout: str) -> list[str]:
    """Extract test names from `libtest --list --format terse` output, rejecting unrecognized lines."""
    tests: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.endswith(": test"):
            name = line[:-6]
            if not name:
                raise ValueError(f"empty test name in libtest list line: {raw!r}")
            tests.append(name)
        elif line.endswith(": benchmark"):
            continue
        else:
            raise ValueError(f"unrecognized libtest --list line: {raw!r}")
    return sorted(tests)


def parse_share(share: str) -> tuple[int, int]:
    parts = share.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid share {share!r}: expected K/N")
    index, total = int(parts[0]), int(parts[1])
    if total < 1 or not (1 <= index <= total):
        raise ValueError(f"invalid share {share!r}: expected 1 <= K <= N")
    return index, total


def parse_cargo_messages(
    lines: Iterable[str],
    *,
    workspace_root: Path,
    target_dir: Path,
    package_info: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Parse Cargo JSON messages into deterministic test binary descriptors and each of `HELPERS`' files, by its
    variable, all relative to `target_dir`."""
    ws_resolved = workspace_root.resolve()
    target_resolved = target_dir.resolve()
    seen_exes: dict[str, dict[str, Any]] = {}
    helpers: dict[str, str] = {}

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed Cargo JSON on stdout line {line_no}: {raw_line!r}") from exc
        if not isinstance(msg, dict):
            raise ValueError(f"expected JSON object on Cargo stdout line {line_no}: {raw_line!r}")
        reason = msg.get("reason")
        if reason == "compiler-artifact":
            executable = msg.get("executable")
            if not executable or not msg.get("profile", {}).get("test"):
                continue
            exe_path = Path(executable).resolve()
            rel_exe = exe_path.relative_to(target_resolved).as_posix()
            pkg_id = msg["package_id"]
            pkg_name, pkg_version = package_info[pkg_id]
            manifest_dir = (
                Path(msg["manifest_path"]).resolve().parent.relative_to(ws_resolved).as_posix()
            )
            target = msg["target"]
            seen_exes[rel_exe] = {
                "package": pkg_name,
                "pkg_version": pkg_version,
                "target": target["name"],
                "target_kind": list(target.get("kind", [])),
                "manifest_dir": manifest_dir,
                "rel_exe": rel_exe,
            }
        elif reason == "build-script-executed":
            for env_pair in msg.get("env", []):
                if not isinstance(env_pair, list) or len(env_pair) != 2:
                    continue
                key, value = env_pair
                if key not in HELPERS or not value:
                    continue
                helper = Path(value).resolve()
                if not helper.is_file():
                    raise FileNotFoundError(f"{key} points to missing file: {helper}")
                helpers[key] = helper.relative_to(target_resolved).as_posix()

    binaries = sorted(
        seen_exes.values(),
        key=lambda b: (b["package"], b["target_kind"], b["target"], b["rel_exe"]),
    )
    if any(b["package"] == "rime-highs" for b in binaries) and not helpers:
        raise RuntimeError(
            "rime-highs test binary built without RIME_HIGHS_BUILD_SCRIPT in Cargo messages"
        )
    return binaries, helpers


def _binary_env(
    base_env: dict[str, str],
    *,
    workspace_root: Path,
    target_dir: Path,
    entry: dict[str, Any],
    helpers: dict[str, str],
) -> dict[str, str]:
    env = dict(base_env)
    env.update({key: str(target_dir / rel) for key, rel in helpers.items()})
    env["CARGO_MANIFEST_DIR"] = str(workspace_root / entry["manifest_dir"])
    env["CARGO_PKG_NAME"] = entry["package"]
    env["CARGO_PKG_VERSION"] = entry["pkg_version"]
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["CARGO_TARGET_TMPDIR"] = str(target_dir / "tmp")
    return env


def pack_bundle(
    *,
    workspace_root: Path,
    target_dir: Path,
    binaries: list[dict[str, Any]],
    helpers: dict[str, str],
    out_path: Path,
    libraries: Iterable[str] = (),
) -> dict[str, Any]:
    """Enumerate tests for every compiled binary once and archive binaries + manifest, with `libraries` of `target_dir`,
    which no test here reads, for what a shard runs beside them."""
    if not binaries:
        raise RuntimeError("no compiled test binaries found")
    ws_resolved = workspace_root.resolve()
    target_resolved = target_dir.resolve()
    (target_resolved / "tmp").mkdir(parents=True, exist_ok=True)

    enumerated: list[dict[str, Any]] = []
    total_tests = 0
    for entry in binaries:
        exe = target_resolved / entry["rel_exe"]
        if not exe.is_file():
            raise FileNotFoundError(f"compiled test binary missing: {exe}")
        proc = subprocess.run(
            [str(exe), "--list", "--format", "terse"],
            cwd=ws_resolved / entry["manifest_dir"],
            env=_binary_env(
                os.environ,
                workspace_root=ws_resolved,
                target_dir=target_resolved,
                entry=entry,
                helpers=helpers,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"failed to list tests for {entry['package']}::{entry['target']} ({exe}):\n"
                f"{proc.stderr or proc.stdout}"
            )
        tests = parse_test_list(proc.stdout)
        total_tests += len(tests)
        enumerated.append({**entry, "tests": tests})

    if total_tests == 0:
        raise RuntimeError("workspace test inventory is empty across all compiled test binaries")

    manifest = {
        "format": 2,
        "binaries": enumerated,
        "helpers": helpers,
    }
    rel_files = sorted({b["rel_exe"] for b in enumerated} | set(helpers.values()) | set(libraries))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as meta_dir:
        meta_path = Path(meta_dir) / MANIFEST_NAME
        meta_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
        subprocess.run(
            [
                "tar",
                "--format=posix",
                "-I",
                "zstd -T0 -3",
                "-cf",
                str(out_path),
                "-C",
                meta_dir,
                MANIFEST_NAME,
                "-C",
                str(target_resolved),
                *rel_files,
            ],
            check=True,
        )
    size_mib = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Packed {len(enumerated)} test binaries ({total_tests} tests) + "
        f"{len(helpers)} helper files -> {out_path} ({size_mib:.1f} MiB)"
    )
    return manifest


def shard_index(
    package: str, target_kind: list[str], target: str, test_name: str, share_total: int
) -> int:
    """Stable 1-based shard index keyed by test identity so unrelated additions never shift shards."""
    kind = ",".join(target_kind)
    key = f"{package}\0{kind}\0{target}\0{test_name}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return (int.from_bytes(digest, "little") % share_total) + 1


def test_key(entry: dict[str, Any], test_name: str) -> str:
    """A test's name in `SECONDS`: its package, its target's kinds and name, and its own."""
    return " ".join((entry["package"], ",".join(entry.get("target_kind", [])), entry["target"], test_name))


def partition_manifest(
    binaries: list[dict[str, Any]], share_index: int, share_total: int, seconds: Mapping[str, float]
) -> list[tuple[dict[str, Any], list[str]]]:
    """Partition enumerated tests by stable test identity across all binaries, none of a binary's shares past an even
    part of it: a test whose own is full goes to the next with room. By the identity alone three of the eight dearest
    certificates came to one share, whose job took nine minutes beside others of one (2026-12-30). Then by `seconds`:
    while a test that has them, the dearest first, takes the dearest share's below the cheapest's by more, it moves
    there, a test with none counted at the median; one with none never moves, so a test added moves no other where no
    measured one can even the shares out (2026-12-31: two certificates of 281 s together held one share 335 s, the
    others 48 to 184)."""
    if share_total < 1 or not (1 <= share_index <= share_total):
        raise ValueError(f"invalid share {share_index}/{share_total}")
    assigned: dict[str, int] = {}
    for entry in binaries:
        most = -(-len(entry["tests"]) // share_total)
        held = dict.fromkeys(range(1, share_total + 1), 0)
        for test_name in sorted(entry["tests"]):
            share = shard_index(
                entry["package"], entry.get("target_kind", []), entry["target"], test_name, share_total
            )
            while held[share] == most:
                share = share % share_total + 1
            held[share] += 1
            assigned[test_key(entry, test_name)] = share
    # In whole milliseconds, so each move below lowers the loads' sum of squares exactly, and the moves end.
    measured = sorted(seconds[key] for key in assigned if key in seconds)
    middle = measured[len(measured) // 2] if measured else 1.0
    cost = {key: round(1000 * seconds.get(key, middle)) for key in assigned}
    load = dict.fromkeys(range(1, share_total + 1), 0)
    for key, share in assigned.items():
        load[share] += cost[key]
    # A test of no measurable time evens nothing out, and would move back and forth for ever.
    movable = sorted((key for key in assigned if key in seconds and cost[key] > 0), key=lambda key: (-cost[key], key))
    # Each move takes less than the two shares' gap, so the loads' sum of squares falls each time: it ends.
    while True:
        dearest = max(load, key=lambda share: (load[share], -share))
        cheapest = min(load, key=lambda share: (load[share], share))
        gap = load[dearest] - load[cheapest]
        if (moved := next((key for key in movable if assigned[key] == dearest and cost[key] < gap), None)) is None:
            break
        assigned[moved] = cheapest
        load[dearest] -= cost[moved]
        load[cheapest] += cost[moved]
    plan: list[tuple[dict[str, Any], list[str]]] = []
    for entry in binaries:
        if selected := [test_name for test_name in entry["tests"] if assigned[test_key(entry, test_name)] == share_index]:
            plan.append((entry, selected))
    return plan


def run_bundle(
    *,
    bundle_path: Path,
    workspace_root: Path,
    target_dir: Path,
    share: str,
    extra_args: list[str],
    seconds_out: Path | None = None,
) -> int:
    """Unpack a prebuilt test bundle into `target_dir` and run one deterministic shard, balanced by the tree's `SECONDS`;
    each test's seconds as it ran here written to `seconds_out`."""
    share_index, share_total = parse_share(share)
    ws_resolved = workspace_root.resolve()
    target_resolved = target_dir.resolve()
    (target_resolved / "tmp").mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["tar", "--zstd", "-xf", str(bundle_path), "-C", str(target_resolved)],
        check=True,
    )
    manifest = json.loads((target_resolved / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("format") != 2:
        raise RuntimeError(f"unsupported test bundle manifest format: {manifest.get('format')!r}")
    total_inventory = sum(len(b["tests"]) for b in manifest["binaries"])
    if total_inventory == 0:
        raise RuntimeError("test bundle manifest has an empty workspace test inventory")

    seconds = json.loads((ws_resolved / SECONDS).read_text(encoding="utf-8"))
    shard_plan = partition_manifest(manifest["binaries"], share_index, share_total, seconds)
    ran: dict[str, float] = {}
    total_selected = sum(len(tests) for _, tests in shard_plan)
    print(
        f"Running share {share_index}/{share_total}: "
        f"{total_selected} tests across {len(shard_plan)} binaries",
        flush=True,
    )

    # As many at once as there are cores: a binary of one long test leaves the others idle.
    def run(planned: tuple[dict[str, Any], list[str]]) -> str | None:
        entry, tests = planned
        exe = target_resolved / entry["rel_exe"]
        if not exe.is_file():
            raise FileNotFoundError(f"unpacked test binary missing: {exe}")
        began = time.monotonic()
        # libtest's own seconds for each test, which a stable toolchain's gives under RUSTC_BOOTSTRAP alone.
        proc = subprocess.run(
            [str(exe), "--exact", "-Z", "unstable-options", "--report-time", *extra_args, "--", *tests],
            cwd=ws_resolved / entry["manifest_dir"],
            env={**_binary_env(
                os.environ,
                workspace_root=ws_resolved,
                target_dir=target_resolved,
                entry=entry,
                helpers=manifest["helpers"],
            ), "RUSTC_BOOTSTRAP": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        ran.update((test_key(entry, name), float(taken))
                   for name, taken in REPORTED.findall(proc.stdout.decode(errors="replace")))
        name = f"{entry['package']}::{entry['target']}"
        # Written whole: the outputs of those that end together do not mix.
        sys.stdout.buffer.write(
            f"=== {name} ({len(tests)} tests, {time.monotonic() - began:.0f} s) ===\n".encode() + proc.stdout
        )
        sys.stdout.flush()
        return f"{name} (exit {proc.returncode})" if proc.returncode else None

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        failures = [failure for failure in pool.map(run, shard_plan) if failure]
    if seconds_out is not None:
        seconds_out.parent.mkdir(parents=True, exist_ok=True)
        seconds_out.write_text(json.dumps(ran, sort_keys=True), encoding="utf-8")

    if failures:
        print("FAILED test binaries:", ", ".join(failures), file=sys.stderr, flush=True)
        return 1
    return 0


def _load_package_info(manifest_path: Path, cargo_prefix: list[str]) -> dict[str, tuple[str, str]]:
    proc = subprocess.run(
        [
            *cargo_prefix,
            "metadata",
            "--manifest-path",
            str(manifest_path),
            "--format-version",
            "1",
            "--no-deps",
            "--locked",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    return {pkg["id"]: (pkg["name"], pkg["version"]) for pkg in meta["packages"]}


def _cmd_build(args: argparse.Namespace) -> int:
    cargo_prefix = ["sh", "tools/rust_toolchain.sh", "cargo"]
    pkg_info = _load_package_info(args.manifest_path, cargo_prefix)
    cmd = [
        *cargo_prefix,
        "test",
        "--manifest-path",
        str(args.manifest_path),
        "--tests",
        "--no-run",
        "--release",
        "--locked",
        "--message-format=json-render-diagnostics",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        return proc.returncode
    lines = proc.stdout.splitlines()
    binaries, helpers = parse_cargo_messages(
        lines,
        workspace_root=args.workspace_root,
        target_dir=args.target_dir,
        package_info=pkg_info,
    )
    if args.library:
        # The packages of the tests but for the Python extension: any others would have other features, and compile again.
        built = subprocess.run([*cargo_prefix, "build", "--manifest-path", str(args.manifest_path), "--release", "--locked",
                                "--workspace", *(f"--exclude={name}" for name in ("rime-py", "rime-runtime", "rime-pjrt-cuda"))],
                               check=False)
        if built.returncode != 0:
            return built.returncode
    pack_bundle(
        workspace_root=args.workspace_root,
        target_dir=args.target_dir,
        binaries=binaries,
        helpers=helpers,
        out_path=args.out,
        libraries=args.library,
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    extra_args = list(args.extra_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    return run_bundle(
        bundle_path=args.bundle,
        workspace_root=args.workspace_root,
        target_dir=args.target_dir,
        share=args.share,
        extra_args=extra_args,
        seconds_out=args.seconds_out,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--manifest-path", type=Path, required=True)
    p_build.add_argument("--workspace-root", type=Path, default=Path("."))
    p_build.add_argument("--target-dir", type=Path, required=True)
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--library", action="append", default=[], help="a library of the workspace to carry too, by its path in the target directory")

    p_run = sub.add_parser("run")
    p_run.add_argument("--bundle", type=Path, required=True)
    p_run.add_argument("--workspace-root", type=Path, default=Path("."))
    p_run.add_argument("--target-dir", type=Path, required=True)
    p_run.add_argument("--share", required=True)
    p_run.add_argument("--seconds-out", type=Path, help="where each test's seconds as it ran here are written")
    p_run.add_argument("extra_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.command == "build":
        return _cmd_build(args)
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
