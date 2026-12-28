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
# Build-time CUDA 13.0 headers + libclang for `bindgen` in `rime-pjrt-cuda` (`cuda-bindings`);
# building against 13.0 (driver 580+) covers CUDA 13.0..13.4 hosts without requiring 13.4 drivers
# (`libcuda.so.1` and `libnccl.so.2` are loaded via `dlopen` at runtime, zero NVIDIA files bundled).
CUDA_HEADER_PKGS = (
    "nvidia-cuda-runtime==13.0.88",
    "nvidia-cuda-crt==13.0.88",
    "nvidia-curand==10.4.4.72",
    "nvidia-cuda-nvcc==13.0.88",
    "libclang==18.1.1",
)
PTXAS_PKGS = ("nvidia-cuda-nvcc==13.4.92",)


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
    return proc.stdout.strip()


def build_env_and_path(
    *,
    mode: str,
    venv_python: Path,
    rust_home: Path,
    ptxas: Path | None = None,
    zig_dir: Path | None = None,
    cuda_toolkit: Path | None = None,
    libclang_dir: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Compute GITHUB_ENV and GITHUB_PATH entries without dereferencing venv Python symlinks."""
    venv_py = Path(os.path.abspath(venv_python))
    venv_bin = venv_py.parent
    env_lines = [
        f"DEW_RUST_HOME={rust_home}",
        f"CARGO_TARGET_DIR={rust_home / 'target'}",
    ]
    if mode != "test-run":
        env_lines.append(f"PYO3_PYTHON={venv_py}")

    path_entries: list[str] = []
    if mode in ("clippy", "test-run"):
        if ptxas is None:
            raise ValueError(f"mode={mode!r} requires ptxas")
        env_lines.append(f"DEW_PTXAS={ptxas}")
        env_lines.append("DEW_REQUIRE_PTXAS=1")
    if mode == "packages":
        if zig_dir is None:
            raise ValueError("mode='packages' requires zig_dir")
        if cuda_toolkit is not None:
            env_lines.append(f"CUDA_TOOLKIT_PATH={cuda_toolkit}")
        if libclang_dir is not None:
            env_lines.append(f"LIBCLANG_PATH={libclang_dir}")
        path_entries.append(str(zig_dir))
    path_entries.append(str(venv_bin))
    return env_lines, path_entries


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

    py = Path(os.path.abspath(venv_dir / "bin" / "python"))
    packages: list[str] = []
    if args.mode == "packages":
        packages.extend(PACKAGING_PKGS)
    elif args.mode in ("clippy", "test-run"):
        packages.extend(PTXAS_PKGS)
    if packages:
        subprocess.run(["uv", "pip", "install", "--python", str(py), *packages], check=True)
    if args.mode == "packages":
        subprocess.run(
            ["uv", "pip", "install", "--python", str(py), "--no-deps", *CUDA_HEADER_PKGS],
            check=True,
        )

    ptxas: Path | None = None
    if args.mode in ("clippy", "test-run"):
        ptxas_str = _run(
            [
                str(py),
                "-c",
                (
                    "import importlib.util, os, pathlib; "
                    "spec = importlib.util.find_spec('nvidia.cu13'); "
                    "assert spec and spec.submodule_search_locations, 'nvidia.cu13 missing'; "
                    "p = next((pathlib.Path(os.path.abspath(loc)) / 'bin' / 'ptxas' "
                    "for loc in spec.submodule_search_locations "
                    "if (pathlib.Path(os.path.abspath(loc)) / 'bin' / 'ptxas').is_file()), None); "
                    "assert p is not None, 'ptxas binary missing'; "
                    "print(p)"
                ),
            ]
        )
        subprocess.run([ptxas_str, "--version"], check=True)
        ptxas = Path(ptxas_str)

    zig_dir: Path | None = None
    cuda_toolkit: Path | None = None
    libclang_dir: Path | None = None
    if args.mode == "packages":
        zig_dir = Path(
            _run(
                [
                    str(py),
                    "-c",
                    "import os, pathlib, ziglang; print(pathlib.Path(os.path.abspath(ziglang.__file__)).parent)",
                ]
            )
        )
        site = Path(_run([str(py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"]))
        cuda_toolkit = site / "nvidia" / "cu13"
        libclang_dir = site / "clang" / "native"
        if not (cuda_toolkit / "include" / "cuda.h").is_file():
            raise FileNotFoundError(f"CUDA headers missing under {cuda_toolkit}")
        if not libclang_dir.is_dir():
            raise FileNotFoundError(f"libclang native dir missing under {libclang_dir}")

    env_lines, path_entries = build_env_and_path(
        mode=args.mode,
        venv_python=py,
        rust_home=Path.home() / ".cache" / "dew" / "rust",
        ptxas=ptxas,
        zig_dir=zig_dir,
        cuda_toolkit=cuda_toolkit,
        libclang_dir=libclang_dir,
    )

    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env_f:
        for line in env_lines:
            env_f.write(f"{line}\n")
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as path_f:
        for entry in path_entries:
            path_f.write(f"{entry}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
