#!/usr/bin/env python3
"""Run Rime's emulated GPU numerics (`rime-runtime --test numerics`) on Modal CPU.

Replaces the three 30-45 min GitHub Actions emulation jobs (`b200`, `h100`, `a100-80`) so
emulated GPU verification never consumes GHA's shared 40-job cap. Builds the `numerics`
test binary once on a 16-vCPU Modal CPU container (persisting Cargo caches and the built
binary in a Modal Volume), lists matching tests, and fans out shards across parallel Modal
CPU containers (each running `--test-threads 1` for isolated `nvgpu-lean` emulator state).

Usage:
    modal run tools/ci/modal_numerics.py --ref <branch-or-sha>
    modal run tools/ci/modal_numerics.py --ref main --gpus b200,h100,a100-80 --shards 12
    modal run tools/ci/modal_numerics.py --ref work/my-branch --filter attention --log-dir ./out
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_URL = os.environ.get("RIME_REPO_URL", "https://github.com/AshishKumar4/rime.git")
APP_NAME = "rime-emulated-numerics"
CACHE_VOL_NAME = "rime-numerics-cache-v1"
RUSTUP_VERSION = "1.29.3"
RUSTUP_X86_64_SHA256 = "b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55"
DEFAULT_GPUS = ("b200", "h100", "a100-80")


def _read_repo_pins() -> tuple[str, str, str]:
    """Read the `nvgpu-lean` bundle and Rust channel pins from `.github/workflows/runtime.yml` and
    `rust-toolchain.toml` locally (single source of truth; remote containers never build the image)."""
    parents = Path(__file__).resolve().parents
    if len(parents) < 3:
        return ("", "", os.environ.get("RIME_BAKED_RUST_CHANNEL", ""))
    root = parents[2]
    runtime_yml = root / ".github/workflows/runtime.yml"
    toolchain_toml = root / "rust-toolchain.toml"
    if not runtime_yml.is_file() or not toolchain_toml.is_file():
        return ("", "", os.environ.get("RIME_BAKED_RUST_CHANNEL", ""))
    rt = runtime_yml.read_text()
    url = re.search(r"^\s*BUNDLE:\s*(\S+)\s*$", rt, flags=re.MULTILINE)
    sha = re.search(r"^\s*SHA256:\s*([0-9a-f]{64})\s*$", rt, flags=re.MULTILINE)
    tc = re.search(r'^\s*channel\s*=\s*"([^"]+)"', toolchain_toml.read_text(), flags=re.MULTILINE)
    if not (url and sha and tc):
        raise RuntimeError("Could not parse nvgpu-lean bundle pin or rust-toolchain.toml")
    return (url.group(1), sha.group(1), tc.group(1))


NVGPU_BUNDLE_URL, NVGPU_BUNDLE_SHA256, RUST_CHANNEL = _read_repo_pins()

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True, version=2)

numerics_image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install(
        "ca-certificates",
        "curl",
        "git",
        "gcc",
        "g++",
        "clang",
        "libc6-dev",
        "pkg-config",
        "cmake",
        "make",
    )
    # Pinned CUDA 13.4 toolkit wheels matching `.github/workflows/runtime.yml`.
    .run_commands(
        "python3 -m venv /opt/cuda-venv && "
        "/opt/cuda-venv/bin/pip install --quiet --no-cache-dir --no-deps "
        "nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 "
        "nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1"
    )
    # Pinned nvgpu-lean emulated GPU bundle matching `.github/workflows/runtime.yml`.
    .run_commands(
        f"mkdir -p /opt/nvgpu && cd /opt/nvgpu && "
        f"curl -fsSL --retry 3 -o bundle.tar.gz '{NVGPU_BUNDLE_URL}' && "
        f"echo '{NVGPU_BUNDLE_SHA256}  bundle.tar.gz' | sha256sum -c - && "
        f"tar xzf bundle.tar.gz && rm -f bundle.tar.gz"
    )
    # Pinned rustup + Rust channel matching `rust-toolchain.toml` and `tools/rust_toolchain.sh`.
    .run_commands(
        f"mkdir -p /opt/rust && "
        f"curl -fsSL --retry 3 -o /opt/rust/rustup-init "
        f"'https://static.rust-lang.org/rustup/archive/{RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init' && "
        f"echo '{RUSTUP_X86_64_SHA256}  /opt/rust/rustup-init' | sha256sum -c - && "
        f"chmod +x /opt/rust/rustup-init && "
        f"RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo "
        f"/opt/rust/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain {RUST_CHANNEL} && "
        f"rm -f /opt/rust/rustup-init"
    )
    .env(
        {
            "RUSTUP_HOME": "/opt/rust/rustup",
            "RIME_BAKED_RUST_CHANNEL": RUST_CHANNEL,
            "PATH": "/opt/rust/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        }
    )
)


def _cuda_env() -> dict[str, str]:
    site = subprocess.check_output(
        ["/opt/cuda-venv/bin/python", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    return {
        "CUDA_TOOLKIT_PATH": f"{site}/nvidia/cu13",
        "DEW_PTXAS": f"{site}/nvidia/cu13/bin/ptxas",
        "LIBCLANG_PATH": f"{site}/clang/native",
        "NCCL_PATH": f"{site}/nvidia/nccl",
    }


def _resolve_sha(ref: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    for candidate in (f"refs/heads/{ref}", f"refs/tags/{ref}", ref):
        proc = subprocess.run(
            ["git", "ls-remote", REPO_URL, candidate],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].split()[0]
    proc = subprocess.run(["git", "rev-parse", f"{ref}^{{commit}}"], capture_output=True, text=True)
    if proc.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", proc.stdout.strip()):
        return proc.stdout.strip()
    raise SystemExit(f"Could not resolve ref {ref!r} on {REPO_URL}")


def _list_tests_in_bin(bin_path: str, test_filter: str) -> list[str]:
    env = os.environ.copy()
    env.update(_cuda_env())
    filter_arg = shlex.quote(test_filter) if test_filter else ""
    shell_cmd = (
        f"set -euo pipefail; "
        f". /opt/nvgpu/nvgpu-lean/env.sh; "
        f"exec {shlex.quote(bin_path)} --list --format terse {filter_arg}"
    )
    proc = subprocess.run(["bash", "-c", shell_cmd], env=env, capture_output=True, text=True, check=True)
    tests = []
    for line in proc.stdout.splitlines():
        if line.endswith(": test"):
            tests.append(line[: -len(": test")])
    return tests


@app.function(
    image=numerics_image,
    cpu=16.0,
    memory=32768,
    timeout=1800,
    volumes={"/cache": cache_vol},
)
def build_numerics(sha: str, repo_url: str, test_filter: str = "") -> dict:
    """Build `rime-runtime --test numerics` once, persist it in `/cache/builds/<sha>/`, and list tests."""
    t0 = time.monotonic()
    bin_path = Path(f"/cache/builds/{sha}/numerics")
    cached = bin_path.is_file()
    if not cached:
        work = Path(f"/tmp/rime-build-{sha[:12]}")
        subprocess.run(["rm", "-rf", str(work)], check=True)
        work.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(work)], check=True)
        subprocess.run(["git", "-C", str(work), "fetch", "-q", "--depth=1", repo_url, sha], check=True)
        subprocess.run(["git", "-C", str(work), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)

        env = os.environ.copy()
        env.update(_cuda_env())
        env["CARGO_HOME"] = "/cache/cargo"
        env["CARGO_TARGET_DIR"] = "/cache/target"
        Path("/cache/cargo").mkdir(parents=True, exist_ok=True)
        Path("/cache/target").mkdir(parents=True, exist_ok=True)

        tc_text = (work / "rust-toolchain.toml").read_text()
        m = re.search(r'channel\s*=\s*"([^"]+)"', tc_text)
        if m and m.group(1) != RUST_CHANNEL:
            subprocess.run(
                ["rustup", "toolchain", "install", "--no-self-update", "--profile", "minimal", m.group(1)],
                env=env,
                check=True,
            )

        cmd = [
            "cargo",
            "test",
            "--manifest-path",
            str(work / "rust/crates/rime-runtime/Cargo.toml"),
            "--release",
            "--locked",
            "--test",
            "numerics",
            "--no-run",
            "--message-format=json",
        ]
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"cargo build failed (exit {proc.returncode}):\n"
                f"{proc.stderr[-8000:]}\n{proc.stdout[-4000:]}"
            )

        executable: str | None = None
        for line in proc.stdout.splitlines():
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "numerics":
                exe = msg.get("executable")
                if exe:
                    executable = exe
        if not executable or not Path(executable).is_file():
            raise RuntimeError("cargo did not report a `numerics` test executable")

        bin_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_bin = bin_path.with_suffix(".tmp")
        subprocess.run(["cp", "-f", executable, str(tmp_bin)], check=True)
        tmp_bin.chmod(0o755)
        tmp_bin.replace(bin_path)

        builds_dir = Path("/cache/builds")
        entries = sorted(builds_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in entries[6:]:
            subprocess.run(["rm", "-rf", str(stale)], check=False)

        cache_vol.commit()

    tests = _list_tests_in_bin(str(bin_path), test_filter)
    return {
        "sha": sha,
        "cached": cached,
        "seconds": round(time.monotonic() - t0, 1),
        "bin": str(bin_path),
        "tests": tests,
    }


@app.function(
    image=numerics_image,
    cpu=2.0,
    memory=8192,
    timeout=1800,
    volumes={"/cache": cache_vol.read_only()},
)
def run_gpu_shard(sha: str, gpu: str, shard_idx: int, tests: list[str]) -> dict:
    """Run one shard of exact `numerics` test names against one emulated GPU (`--test-threads 1`)."""
    t0 = time.monotonic()
    bin_path = f"/cache/builds/{sha}/numerics"
    env = os.environ.copy()
    env.update(_cuda_env())
    env["NVGPU_LEAN_GPU"] = gpu
    quoted_tests = " ".join(shlex.quote(t) for t in tests)
    shell_cmd = (
        f"set -euo pipefail; "
        f". /opt/nvgpu/nvgpu-lean/env.sh; "
        f"exec {shlex.quote(bin_path)} --test-threads 1 --exact {quoted_tests}"
    )
    proc = subprocess.run(["bash", "-c", shell_cmd], env=env, capture_output=True, text=True)
    output = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    passed = len(re.findall(r"^test \S+ \.\.\. ok$", output, flags=re.MULTILINE))
    ignored = len(re.findall(r"^test \S+ \.\.\. ignored", output, flags=re.MULTILINE))
    failed = re.findall(r"^test (\S+) \.\.\. FAILED$", output, flags=re.MULTILINE)
    return {
        "gpu": gpu,
        "shard": shard_idx,
        "exit": proc.returncode,
        "seconds": round(time.monotonic() - t0, 1),
        "passed": passed,
        "ignored": ignored,
        "failed_tests": failed,
        "output": output,
    }


@app.local_entrypoint()
def main(
    ref: str = "HEAD",
    gpus: str = ",".join(DEFAULT_GPUS),
    filter: str = "",
    shards: int = 16,
    log_dir: str = "",
) -> None:
    t_total = time.monotonic()
    sha = _resolve_sha(ref)
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    if not gpu_list:
        raise SystemExit("--gpus must name at least one target (b200, h100, a100-80)")
    if shards < 1:
        raise SystemExit("--shards must be >= 1")

    print(f"Building rime-runtime numerics for {ref} ({sha[:12]}) on Modal CPU...", flush=True)
    build_info = build_numerics.remote(sha, REPO_URL, filter)
    tests: list[str] = build_info["tests"]
    if not tests:
        raise SystemExit(f"No tests matched filter {filter!r} in numerics binary for {sha[:12]}")

    n_shards = min(shards, len(tests))
    per_shard: list[list[str]] = [[] for _ in range(n_shards)]
    for i, name in enumerate(tests):
        per_shard[i % n_shards].append(name)

    work_items = [
        (sha, gpu, s_idx, shard_tests)
        for gpu in gpu_list
        for s_idx, shard_tests in enumerate(per_shard)
    ]
    print(
        f"Build ready in {build_info['seconds']}s (cached={build_info['cached']}). "
        f"Running {len(tests)} tests across {gpu_list} x {n_shards} shards ({len(work_items)} containers)...",
        flush=True,
    )

    shard_results = list(run_gpu_shard.starmap(work_items))

    by_gpu: dict[str, list[dict]] = {g: [] for g in gpu_list}
    for r in shard_results:
        by_gpu[r["gpu"]].append(r)

    out_dir = Path(log_dir) if log_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("\nGPU       EXIT  MAX_S   SUM_S   RESULT")
    print("--------  ----  ------  ------  ---------------------------------------------")
    any_failed = False
    for gpu in gpu_list:
        rows = sorted(by_gpu[gpu], key=lambda r: r["shard"])
        exits = [r["exit"] for r in rows]
        worst_exit = next((e for e in exits if e != 0), 0)
        max_s = max(r["seconds"] for r in rows)
        sum_s = sum(r["seconds"] for r in rows)
        passed = sum(r["passed"] for r in rows)
        ignored = sum(r["ignored"] for r in rows)
        failed_tests = [t for r in rows for t in r["failed_tests"]]
        status = "OK" if worst_exit == 0 else f"FAIL({worst_exit})"
        summary = f"{passed} passed; {len(failed_tests)} failed; {ignored} ignored ({len(rows)} shards)"
        print(f"{gpu:<8}  {status:<4}  {max_s:>5.1f}s  {sum_s:>5.1f}s  {summary}")
        combined = "\n".join(
            f"=== shard {r['shard']} (exit={r['exit']}, {r['seconds']}s) ===\n{r['output']}"
            for r in rows
        )
        if out_dir is not None:
            (out_dir / f"numerics-{sha[:12]}-{gpu}.log").write_text(combined)
        if worst_exit != 0:
            any_failed = True
            if failed_tests:
                print(f"  failed tests ({gpu}): {', '.join(failed_tests)}")
            for r in rows:
                if r["exit"] != 0:
                    tail = "\n".join(r["output"].splitlines()[-40:])
                    print(f"--- {gpu} shard {r['shard']} tail ---\n{tail}\n--- end ---")

    print(f"\nTotal wall time: {time.monotonic() - t_total:.1f}s")
    if any_failed:
        sys.exit(1)
