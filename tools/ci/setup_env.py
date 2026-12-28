#!/usr/bin/env python3
"""Configure the isolated Python 3.12, ptxas, and packaging environment for CI jobs."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGING_PKGS = (
    "packaging",
    "pytest",
    "auditwheel==6.8.2",
    "patchelf==0.19.3.0",
    "ziglang==0.17.1",
    "cargo-zigbuild==0.25.0",
)
PTXAS_PKGS = ("nvidia-cuda-nvcc==13.4.92",)


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
    return proc.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("clippy", "test-build", "test-run", "packages"), required=True)
    args = parser.parse_args(argv)

    runner_temp = Path(os.environ["RUNNER_TEMP"])
    venv_dir = runner_temp / "ci-venv"
    if venv_dir.exists():
        shutil.rmtree(venv_dir)

    venv_cmd = ["uv", "venv", "-p", "3.12", str(venv_dir)]
    if args.mode == "packages":
        venv_cmd.insert(2, "--seed")
    subprocess.run(venv_cmd, check=True)

    py = venv_dir / "bin" / "python"
    packages: list[str] = []
    if args.mode == "packages":
        packages.extend(PACKAGING_PKGS)
    elif args.mode in ("clippy", "test-run"):
        packages.extend(PTXAS_PKGS)
    if packages:
        subprocess.run(["uv", "pip", "install", "--python", str(py), *packages], check=True)

    rust_home = Path.home() / ".cache" / "dew" / "rust"
    env_lines = [
        f"DEW_RUST_HOME={rust_home}",
        f"CARGO_TARGET_DIR={rust_home / 'target'}",
    ]
    if args.mode != "test-run":
        env_lines.append(f"PYO3_PYTHON={py.resolve()}")

    path_entries: list[str] = []
    if args.mode in ("clippy", "test-run"):
        ptxas = _run(
            [
                str(py),
                "-c",
                (
                    "import importlib.util, pathlib; "
                    "spec = importlib.util.find_spec('nvidia.cu13'); "
                    "assert spec and spec.submodule_search_locations, 'nvidia.cu13 missing'; "
                    "p = next((pathlib.Path(loc).resolve() / 'bin' / 'ptxas' "
                    "for loc in spec.submodule_search_locations "
                    "if (pathlib.Path(loc).resolve() / 'bin' / 'ptxas').is_file()), None); "
                    "assert p is not None, 'ptxas binary missing'; "
                    "print(p)"
                ),
            ]
        )
        subprocess.run([ptxas, "--version"], check=True)
        env_lines.append(f"DEW_PTXAS={ptxas}")
        env_lines.append("DEW_REQUIRE_PTXAS=1")

    if args.mode == "packages":
        zig_dir = _run(
            [str(py), "-c", "import pathlib, ziglang; print(pathlib.Path(ziglang.__file__).resolve().parent)"]
        )
        path_entries.append(zig_dir)
    path_entries.append(str(py.resolve().parent))

    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env_f:
        for line in env_lines:
            env_f.write(f"{line}\n")
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as path_f:
        for entry in path_entries:
            path_f.write(f"{entry}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
