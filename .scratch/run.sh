#!/bin/bash
set -euo pipefail
root=$PWD
export REPORT=$PWD/.scratch/out
mkdir -p "$REPORT"
work=$RUNNER_TEMP
base=4dbdcdf73bec7ea48b596fdbfd31939d16095f0d
head=7c041ef780129f1afe67306d4983a876bba4e27e
git fetch --depth=1 origin "$base" "$head"
uv venv -p 3.12 "$work/cuda"
uv pip install --python "$work/cuda/bin/python" --no-deps \
    nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
    nvidia-cuda-nvcc==13.4.92 nvidia-cuda-nvdisasm==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$work/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13" DEW_PTXAS="$site/nvidia/cu13/bin/ptxas" DEW_REQUIRE_PTXAS=1
export LIBCLANG_PATH="$site/clang/native" NCCL_PATH="$site/nvidia/nccl" PATH="$site/nvidia/cu13/bin:$PATH"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
fetch_simulator() {
    curl -fsSL -o "$work/bundle.tar.gz" https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d023d0bb7290/nvgpu-lean-bundle.tar.gz
    echo "987555cb3c26e4f740f520c3dd78081b8e5108177f9fa6cbe795e67905a2803c  $work/bundle.tar.gz" | sha256sum -c -
    tar xzf "$work/bundle.tar.gz" -C "$work"
}
fetch_simulator
. "$work/nvgpu-lean/env.sh"
export NVGPU_LEAN_GPU=b300 NVGPU_LEAN_RACES=1 NVGPU_LEAN_WORKERS=1 NVGPU_LEAN_TIMED=1 NVGPU_LEAN_VERBOSE=1
export CASE=gdn_wub
for side in base head; do
    git worktree add -q --detach "$work/$side" "${!side}"
    (
      cd "$work/$side"
      cp "$root/.scratch/bench.rs" rust/crates/rime-runtime/tests/probe.rs
      OUT="$REPORT/$side" sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --locked --release -p rime-runtime --test probe -- --nocapture
    ) > "$REPORT/$side.log" 2>&1 || { tail -24 "$REPORT/$side.log"; exit 1; }
    grep -E 'races|hazard|device cycles|test result' "$REPORT/$side.log" | tail -12
    sha256sum "$REPORT/$side.raw"
done
cmp "$REPORT/base.raw" "$REPORT/head.raw"
