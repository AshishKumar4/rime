#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d023d0bb7290/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="987555cb3c26e4f740f520c3dd78081b8e5108177f9fa6cbe795e67905a2803c"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
mkdir -p "$RUNNER_TEMP/nvgpu-extract"
tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"

uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"

cp .scratch/tsim_probe_base.rs "$RUNNER_TEMP/tsim_probe_base.rs"
cp .scratch/tsim_probe_rows_new.rs "$RUNNER_TEMP/tsim_probe_rows_new.rs"
cp .scratch/tsim_probe_tile128_ext.rs "$RUNNER_TEMP/tsim_probe_tile128_ext.rs"
. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export NVGPU_LEAN_TIMED=rime
export NVGPU_LEAN_VERBOSE=1

git fetch origin \
  main \
  work/rime-lab-rows-harvest \
  work/rime-lab-tile128-mxfp8

run_parallel_gpus() {
  local label="$1"
  local test_name="$2"
  local suites="$3"
  local pids=()
  for gpu in b300 b200 h100; do
    (
      echo "---- $label ($test_name) GPU=$gpu ----"
      env NVGPU_LEAN_GPU="$gpu" TSIM_SUITES="$suites" \
        sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml \
        --release --locked --test "$test_name" -- --nocapture \
        > ".scratch/out/${label}_${gpu}.txt" 2>&1
    ) &
    pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  for gpu in b300 b200 h100; do
    echo "================ $label GPU=$gpu ================"
    grep -E "=== CASE|tsim|cycles|FAILED|panicked|called|error" ".scratch/out/${label}_${gpu}.txt" || true
  done
  return "$fail"
}

probe_branch() {
  local label="$1"
  local ref="$2"
  local suites="$3"
  local extra_test="$4"

  echo "================ BUILD $label ($ref) ================"
  git checkout -f "$ref"
  cp "$RUNNER_TEMP/tsim_probe_base.rs" rust/crates/rime-runtime/tests/tsim_probe_base.rs
  sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test tsim_probe_base --no-run
  run_parallel_gpus "$label" "tsim_probe_base" "$suites"
  rm -f rust/crates/rime-runtime/tests/tsim_probe_base.rs

  if [ -n "$extra_test" ]; then
    cp "$RUNNER_TEMP/${extra_test}.rs" "rust/crates/rime-runtime/tests/${extra_test}.rs"
    sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test "$extra_test" --no-run
    run_parallel_gpus "${label}_ext" "$extra_test" "all"
    rm -f "rust/crates/rime-runtime/tests/${extra_test}.rs"
  fi
}

probe_branch "parent_main" "origin/main" "gemm_attn,rows_base,bquant" ""
probe_branch "rows_harvest" "origin/work/rime-lab-rows-harvest" "gemm_attn,rows_base" "tsim_probe_rows_new"
probe_branch "tile128_mxfp8" "origin/work/rime-lab-tile128-mxfp8" "gemm_attn,bquant" "tsim_probe_tile128_ext"
