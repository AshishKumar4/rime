#!/usr/bin/env python3
"""Run Rime's Linux x86-64 fast CI (`clippy -D warnings`, `cargo test --workspace`,
`rime-pjrt-host` JAX checks, and optional wheel/xla-archive packaging + Python pytest)
on Modal CPU with a persistent Cargo cache.

Mirrors `.github/workflows/ci.yml`'s `linux-x86_64` `tests` and `packages` jobs so branch
iteration and pre-land checks never wait on GitHub Actions' shared 40-job runner cap.

Usage:
    modal run tools/ci/modal_fast.py --ref <branch-or-sha>
    modal run tools/ci/modal_fast.py --ref work/my-branch --mode all
    modal run tools/ci/modal_fast.py --ref work/my-branch --package rime-ptx --filter cost::
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_URL = os.environ.get("RIME_REPO_URL", "https://github.com/AshishKumar4/rime.git")
APP_NAME = "rime-fast-ci"
CACHE_VOL_NAME = "rime-numerics-cache-v1"
RUSTUP_VERSION = "1.29.3"
RUSTUP_X86_64_SHA256 = "b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55"


def _read_rust_channel() -> str:
    """Read the pinned Rust toolchain channel from `rust-toolchain.toml` locally."""
    parents = Path(__file__).resolve().parents
    if len(parents) < 3:
        return os.environ.get("RIME_BAKED_RUST_CHANNEL", "")
    toolchain_toml = parents[2] / "rust-toolchain.toml"
    if not toolchain_toml.is_file():
        return os.environ.get("RIME_BAKED_RUST_CHANNEL", "")
    m = re.search(r'^\s*channel\s*=\s*"([^"]+)"', toolchain_toml.read_text(), flags=re.MULTILINE)
    if not m:
        raise RuntimeError("Could not parse rust-toolchain.toml channel")
    return m.group(1)


RUST_CHANNEL = _read_rust_channel()

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True, version=2)

fast_image = (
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
    # Pinned packaging, pytest, ptxas, zigbuild, and JAX host-PJRT test environments matching ci.yml.
    .run_commands(
        "python3 -m venv /opt/ci-venv && "
        "/opt/ci-venv/bin/pip install --quiet --no-cache-dir "
        "uv packaging pytest z3-solver auditwheel==6.8.2 patchelf==0.19.3.0 "
        "ziglang==0.17.1 cargo-zigbuild==0.25.0 nvidia-cuda-nvcc==13.4.92 && "
        "python3 -m venv /opt/jax-venv && "
        "/opt/jax-venv/bin/pip install --quiet --no-cache-dir jax==0.12.2 jaxlib==0.12.2"
    )
    # Pinned rustup + Rust channel + clippy under /opt/rust matching tools/rust_toolchain.sh.
    .run_commands(
        f"mkdir -p /opt/rust && "
        f"curl -fsSL --retry 3 -o /opt/rust/rustup-init "
        f"'https://static.rust-lang.org/rustup/archive/{RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init' && "
        f"echo '{RUSTUP_X86_64_SHA256}  /opt/rust/rustup-init' | sha256sum -c - && "
        f"chmod +x /opt/rust/rustup-init && "
        f"RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo "
        f"/opt/rust/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain {RUST_CHANNEL} && "
        f"RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo "
        f"/opt/rust/cargo/bin/rustup component add clippy && "
        f"RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo "
        f"/opt/rust/cargo/bin/rustup -q set auto-self-update disable && "
        f"rm -f /opt/rust/rustup-init"
    )
    .env(
        {
            "DEW_RUST_HOME": "/opt/rust",
            "RUSTUP_HOME": "/opt/rust/rustup",
            "CARGO_HOME": "/opt/rust/cargo",
            "RIME_BAKED_RUST_CHANNEL": RUST_CHANNEL,
            "PYO3_PYTHON": "/opt/ci-venv/bin/python",
            "PATH": "/opt/ci-venv/bin:/opt/rust/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        }
    )
)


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


def _setup_container_env() -> dict[str, str]:
    """Wire persistent Cargo crate/git caches, ptxas, and zig into the container environment.

    Uses a container-private local `CARGO_TARGET_DIR` (`/var/tmp/rime-cargo-target`) seeded from an
    immutable per-`(mode, Cargo.lock, toolchain)` third-party tarball on `/cache` so overlapping
    runs across SHAs never clobber or race each other on the shared Volume.
    """
    env = os.environ.copy()
    Path("/cache/cargo/registry").mkdir(parents=True, exist_ok=True)
    Path("/cache/cargo/git").mkdir(parents=True, exist_ok=True)
    Path("/cache/deps-seed").mkdir(parents=True, exist_ok=True)
    target_dir = Path("/var/tmp/rime-cargo-target")
    subprocess.run(["rm", "-rf", str(target_dir)], check=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Share crates.io / git checkouts on the Modal Volume while keeping rustup binaries in /opt/rust/cargo/bin.
    for sub in ("registry", "git"):
        dst = Path("/opt/rust/cargo") / sub
        src = Path("/cache/cargo") / sub
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            subprocess.run(["rm", "-rf", str(dst)], check=True)
        dst.symlink_to(src)

    env["DEW_RUST_HOME"] = "/opt/rust"
    env["RUSTUP_HOME"] = "/opt/rust/rustup"
    env["CARGO_HOME"] = "/opt/rust/cargo"
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["PYO3_PYTHON"] = "/opt/ci-venv/bin/python"

    # Locate ptxas + zig inside /opt/ci-venv matching ci.yml.
    probe = subprocess.check_output(
        [
            "/opt/ci-venv/bin/python",
            "-c",
            (
                "import hashlib
import importlib.util, json, os; from pathlib import Path; "
                "import ziglang; "
                "spec = importlib.util.find_spec('nvidia.cu13'); "
                "ptxas = next(str(Path(os.path.abspath(loc)) / 'bin' / 'ptxas') "
                "for loc in spec.submodule_search_locations "
                "if (Path(os.path.abspath(loc)) / 'bin' / 'ptxas').is_file()); "
                "print(json.dumps({'ptxas': ptxas, 'zig': str(Path(os.path.abspath(ziglang.__file__)).parent)}))"
            ),
        ],
        text=True,
    )
    paths = json.loads(probe)
    env["DEW_PTXAS"] = paths["ptxas"]
    env["DEW_REQUIRE_PTXAS"] = "1"
    env["PATH"] = f"{paths['zig']}:/opt/ci-venv/bin:/opt/rust/cargo/bin:{env.get('PATH', '')}"
    return env


def _run_step(name: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> dict:
    print(f"[{name}] starting...", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    secs = round(time.monotonic() - t0, 1)
    print(f"[{name}] rc={proc.returncode} ({secs:.1f}s)", flush=True)
    return {
        "name": name,
        "rc": proc.returncode,
        "seconds": secs,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _purge_workspace_artifacts(target_dir: Path) -> None:
    """Drop cached workspace `rime-*` artifacts while keeping third-party deps and CMake caches hot.

    Prevents cross-SHA mtime-skew staleness and `StableCrateId` collisions when concurrent Modal
    containers share one persistent `CARGO_TARGET_DIR` Volume.
    """
    if not target_dir.exists():
        return
    for profile_dir in (
        target_dir / "release",
        target_dir / "debug",
        target_dir / "x86_64-unknown-linux-gnu" / "release",
        target_dir / "x86_64-unknown-linux-gnu" / "debug",
    ):
        if not profile_dir.exists():
            continue
        for top_pat in ("librime_*", "lib_rime*"):
            for p in profile_dir.glob(top_pat):
                p.unlink(missing_ok=True)
        deps = profile_dir / "deps"
        if deps.exists():
            for dep_pat in ("librime_*", "rime_*", "lib_rime*", "_rime*"):
                for p in deps.glob(dep_pat):
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
        fp = profile_dir / ".fingerprint"
        if fp.exists():
            for fp_pat in ("rime-*", "_rime-*"):
                for p in fp.glob(fp_pat):
                    if p.name.startswith("rime-highs-"):
                        continue
                    shutil.rmtree(p, ignore_errors=True)
        # Cargo's new build-dir layout places per-crate fingerprints and rlibs under `<profile>/build/<crate>/`.
        bdir = profile_dir / "build"
        if bdir.exists():
            for b_pat in ("rime-*", "_rime*"):
                for p in bdir.glob(b_pat):
                    if p.name == "rime-highs" or p.name.startswith("rime-highs-"):
                        continue
                    shutil.rmtree(p, ignore_errors=True)


def _seed_path_for(work: Path, mode: str) -> Path:
    h = hashlib.sha256()
    for rel in ("rust/Cargo.lock", "rust-toolchain.toml"):
        p = work / rel
        if p.is_file():
            h.update(p.read_bytes())
    return Path(f"/cache/deps-seed/{mode}-{h.hexdigest()[:16]}.tar")


def _restore_deps_seed(target_dir: Path, seed_path: Path) -> bool:
    if not seed_path.is_file():
        return False
    res = subprocess.run(["tar", "-xf", str(seed_path), "-C", str(target_dir)], capture_output=True)
    if res.returncode != 0:
        return False
    _purge_workspace_artifacts(target_dir)
    return True


def _publish_deps_seed(target_dir: Path, seed_path: Path) -> None:
    if seed_path.is_file() or not target_dir.exists():
        return
    _purge_workspace_artifacts(target_dir)
    tmp_tar = seed_path.with_name(f"{seed_path.name}.tmp.{os.getpid()}")
    try:
        res = subprocess.run(["tar", "-cf", str(tmp_tar), "-C", str(target_dir), "."], capture_output=True)
        if res.returncode == 0:
            os.replace(tmp_tar, seed_path)
            cache_vol.commit()
    finally:
        tmp_tar.unlink(missing_ok=True)


def _checkout_and_toolchain(sha: str, repo_url: str, env: dict[str, str], mode: str) -> tuple[Path, Path]:
    work = Path("/tmp/rime-src")
    subprocess.run(["rm", "-rf", str(work)], check=True)
    work.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    subprocess.run(["git", "-C", str(work), "fetch", "-q", "--depth=1", repo_url, sha], check=True)
    subprocess.run(["git", "-C", str(work), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    tc_text = (work / "rust-toolchain.toml").read_text()
    m = re.search(r'channel\s*=\s*"([^"]+)"', tc_text)
    if m and m.group(1) != RUST_CHANNEL:
        subprocess.run(
            ["rustup", "toolchain", "install", "--no-self-update", "--profile", "minimal", m.group(1)],
            env=env,
            check=True,
        )
        subprocess.run(["rustup", "component", "add", "clippy"], cwd=work, env=env, check=True)
    seed_path = _seed_path_for(work, mode)
    _restore_deps_seed(Path(env["CARGO_TARGET_DIR"]), seed_path)
    return work, seed_path


@app.function(
    image=fast_image,
    cpu=16.0,
    memory=32768,
    timeout=2400,
    volumes={"/cache": cache_vol},
)
def run_fast_tests(
    sha: str,
    repo_url: str,
    package: str = "",
    test_filter: str = "",
    skip_clippy: bool = False,
) -> dict:
    """Checkout `sha` and execute Rime's `linux-x86_64, tests` job on Modal CPU."""
    t_all = time.monotonic()
    env = _setup_container_env()
    work, seed_path = _checkout_and_toolchain(sha, repo_url, env, "tests")

    steps: list[dict] = []
    manifest = str(work / "rust/Cargo.toml")
    focused = bool(package or test_filter)

    if not skip_clippy:
        clippy_cmd = [
            "cargo",
            "clippy",
            "--manifest-path",
            manifest,
            *(["-p", package] if package else ["--workspace"]),
            "--all-targets",
            "--release",
            "--locked",
            "--",
            "-D",
            "warnings",
        ]
        step = _run_step("clippy", clippy_cmd, work, env)
        steps.append(step)
        if step["rc"] != 0:
            return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    test_cmd = [
        "cargo",
        "test",
        "--manifest-path",
        manifest,
        *(["-p", package] if package else ["--workspace"]),
        "--release",
        "--locked",
        *(["--", test_filter] if test_filter else []),
    ]
    step = _run_step("cargo-test", test_cmd, work, env)
    steps.append(step)
    if step["rc"] != 0:
        return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    if not focused:
        pjrt_build = _run_step(
            "pjrt-host-build",
            ["cargo", "build", "--manifest-path", manifest, "-p", "rime-pjrt-host", "--release", "--locked"],
            work,
            env,
        )
        steps.append(pjrt_build)
        if pjrt_build["rc"] != 0:
            return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

        lib_so = f"{env['CARGO_TARGET_DIR']}/release/librime_pjrt_host.so"
        jax_env = env.copy()
        jax_env["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"rime_host:{lib_so}"
        for label, script_cmd in (
            ("pjrt-jax-client", ["/opt/jax-venv/bin/python", "rust/crates/rime-pjrt-host/tests/jax_client.py"]),
            (
                "pjrt-jax-devices",
                ["/opt/jax-venv/bin/python", "rust/crates/rime-pjrt-host/tests/jax_devices.py", lib_so],
            ),
        ):
            step = _run_step(label, script_cmd, work, jax_env)
            steps.append(step)
            if step["rc"] != 0:
                return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    _publish_deps_seed(Path(env["CARGO_TARGET_DIR"]), seed_path)
    return {"sha": sha, "ok": True, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}


@app.function(
    image=fast_image,
    cpu=16.0,
    memory=32768,
    timeout=2400,
    volumes={"/cache": cache_vol},
)
def run_fast_packages(sha: str, repo_url: str, skip_packaging_tests: bool = False) -> dict:
    """Checkout `sha` and execute Rime's `linux-x86_64, packages` job on Modal CPU."""
    t_all = time.monotonic()
    env = _setup_container_env()
    work, seed_path = _checkout_and_toolchain(sha, repo_url, env, "packages")

    steps: list[dict] = []
    if not skip_packaging_tests:
        step = _run_step(
            "packaging-tests",
            ["/opt/ci-venv/bin/pytest", "-v", "tests/test_rime_packaging.py", "tests/test_highs_archive.py"],
            work,
            env,
        )
        steps.append(step)
        if step["rc"] != 0:
            return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    dist_dir = Path(f"/tmp/rime-dist-{sha[:12]}")
    subprocess.run(["rm", "-rf", str(dist_dir)], check=True)
    dist_dir.mkdir(parents=True)
    for label, cmd in (
        (
            "build-wheel",
            ["/opt/ci-venv/bin/python", "rust/packaging/release.py", "wheel", "--glibc", "2.28", "--out-dir", str(dist_dir)],
        ),
        (
            "build-xla-archive",
            ["/opt/ci-venv/bin/python", "rust/packaging/release.py", "xla-archive", "--smoke-link", "--out-dir", str(dist_dir)],
        ),
    ):
        if label == "build-xla-archive":
            # build-wheel runs build_rust.sh from $DEW_RUST_HOME/src; purge workspace rlibs before
            # building rime-xla from /tmp/rime-src into the same CARGO_TARGET_DIR.
            _purge_workspace_artifacts(Path(env["CARGO_TARGET_DIR"]))
        step = _run_step(label, cmd, work, env)
        steps.append(step)
        if step["rc"] != 0:
            return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    wheels = sorted(dist_dir.glob("*.whl"))
    if len(wheels) != 1:
        steps.append({"name": "find-wheel", "rc": 1, "seconds": 0.0, "stdout": "", "stderr": f"expected 1 wheel, got {wheels}"})
        return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    smoke_venv = Path(f"/tmp/rime-smoke-{sha[:12]}")
    subprocess.run(["rm", "-rf", str(smoke_venv)], check=True)
    subprocess.run(["/opt/ci-venv/bin/uv", "venv", "-p", "3.12", str(smoke_venv)], check=True)
    smoke_py = str(smoke_venv / "bin/python")
    subprocess.run(
        ["/opt/ci-venv/bin/uv", "pip", "install", "--python", smoke_py, str(wheels[0]), "pytest", "z3-solver"],
        check=True,
    )
    smoke_code = (
        "import ctypes, importlib.resources, importlib.util, json, pickle, re, sys; "
        "from pathlib import Path; "
        "spec = importlib.util.find_spec('rime'); "
        "xla_so = Path(spec.origin).parent / 'librime_xla.so'; "
        "assert xla_so.is_file(), f'missing {xla_so}'; "
        "lib = ctypes.CDLL(str(xla_so)); lib.rime_xla_abi_version.restype = ctypes.c_uint32; "
        "hdr = Path('rust/crates/rime-xla/include/rime_xla.h').read_text(); "
        "abi = int(re.search(r'#define\\s+RIME_XLA_ABI_VERSION\\s+(\\d+)u\\b', hdr).group(1)); "
        "assert lib.rime_xla_abi_version() == abi; "
        "import rime; "
        "target = rime.facts_catalog_targets()['sm103']; "
        "assert pickle.loads(pickle.dumps(target)) == target; "
        "assert '.entry rime_gemm_s4_' in rime.codegen_emit_stage4_gemm_ptx('sm_103a', m=128, n=128, k=128)['ptx_text']; "
        "parts = json.loads((importlib.resources.files('rime') / 'parts.json').read_text()); "
        "pub = {n for m in (rime, rime._rime) for n in dir(m) if not n.startswith('_')}; "
        "assert parts['format'] == 1 and set(parts['files']) == {'librime_xla.so'} and set(parts['names']) == pub; "
        "print('SMOKE_OK', rime.__version__, target.generation)"
    )
    for label, cmd in (
        ("wheel-smoke", [smoke_py, "-I", "-c", smoke_code]),
        (
            "pytest-suite",
            [
                smoke_py,
                "-m",
                "pytest",
                "-v",
                "tests/test_smt_audit.py",
                "tests/test_stage34_codegen.py",
                "tests/test_canonical_key.py",
                "tests/test_calibrator.py",
                "tests/test_algebra_boundary.py",
            ],
        ),
    ):
        step = _run_step(label, cmd, work, env)
        steps.append(step)
        if step["rc"] != 0:
            return {"sha": sha, "ok": False, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}

    _publish_deps_seed(Path(env["CARGO_TARGET_DIR"]), seed_path)
    return {"sha": sha, "ok": True, "seconds": round(time.monotonic() - t_all, 1), "steps": steps}


@app.local_entrypoint()
def main(
    ref: str = "main",
    mode: str = "tests",
    package: str = "",
    filter: str = "",
    skip_clippy: bool = False,
    skip_packaging_tests: bool = False,
    log_dir: str = "",
) -> None:
    if mode not in ("tests", "packages", "all"):
        raise SystemExit(f"Unsupported --mode {mode!r}; choose 'tests', 'packages', or 'all'")
    sha = _resolve_sha(ref)
    t_wall = time.monotonic()
    print(f"Running Rime fast CI ({mode}) for {sha} ({sha[:12]}) on Modal CPU (16 vCPU/container)...")

    handles = []
    if mode in ("tests", "all"):
        handles.append(
            (
                "tests",
                run_fast_tests.spawn(
                    sha=sha,
                    repo_url=REPO_URL,
                    package=package,
                    test_filter=filter,
                    skip_clippy=skip_clippy,
                ),
            )
        )
    if mode in ("packages", "all"):
        handles.append(
            (
                "packages",
                run_fast_packages.spawn(
                    sha=sha,
                    repo_url=REPO_URL,
                    skip_packaging_tests=skip_packaging_tests,
                ),
            )
        )

    out_dir = Path(log_dir) if log_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    all_ok = True
    billed_seconds = 0.0
    print(f"\n{'JOB':<10}  {'STEP':<20}  {'STATUS':<8}  {'SECONDS':>7}")
    print(f"{'-' * 10}  {'-' * 20}  {'-' * 8}  {'-' * 7}")
    for job_name, handle in handles:
        res = handle.get()
        billed_seconds += float(res["seconds"])
        all_ok = all_ok and bool(res["ok"])
        for step in res["steps"]:
            status = "OK" if step["rc"] == 0 else f"FAIL({step['rc']})"
            print(f"{job_name:<10}  {step['name']:<20}  {status:<8}  {step['seconds']:>6.1f}s")
            if out_dir:
                (out_dir / f"{job_name}-{step['name']}.log").write_text(
                    f"=== STDOUT ===\n{step['stdout']}\n=== STDERR ===\n{step['stderr']}\n",
                    encoding="utf-8",
                )
            if step["rc"] != 0:
                tail = (step["stdout"] + "\n" + step["stderr"])[-6000:]
                print(f"\n--- {job_name}/{step['name']} failure tail ---\n{tail}\n--- end ---")

    wall_s = time.monotonic() - t_wall
    # Modal preemptible CPU rate: 16 vCPU * $0.0000131/s + 32 GiB * $0.00000222/s = $0.00028064/s.
    est_usd = billed_seconds * (16.0 * 0.0000131 + 32.0 * 0.00000222)
    print(
        f"\nWall: {wall_s:.1f}s | Container-s: {billed_seconds:.1f}s "
        f"(sha={sha[:12]}, ok={all_ok}, est_cost=${est_usd:.4f})"
    )
    if not all_ok:
        sys.exit(1)
