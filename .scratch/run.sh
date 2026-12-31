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

cp .scratch/tsim_probe.rs "$RUNNER_TEMP/tsim_probe.rs"
cp .scratch/tsim_probe_mhc_ext.rs "$RUNNER_TEMP/tsim_probe_mhc_ext.rs"
. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export NVGPU_LEAN_TIMED=rime
export NVGPU_LEAN_VERBOSE=1

git fetch origin \
  main \
  work/rime-topk-radix-refine \
  work/rime-chunk-state-peak \
  work/rime-21526-mhc-cuts \
  work/rime-lab-recurrence-harvest

run_sha() {
  local label="$1"
  local ref="$2"
  local suites="$3"
  local extra_env="$4"
  local run_mhc_ext="$5"

  echo "================ PROBE $label ($ref) ================"
  git checkout -f "$ref"
  cp "$RUNNER_TEMP/tsim_probe.rs" rust/crates/rime-runtime/tests/tsim_probe.rs
  sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test tsim_probe --no-run
  for gpu in b300 b200 h100; do
    echo "---- $label GPU=$gpu ----"
    env NVGPU_LEAN_GPU="$gpu" TSIM_SUITES="$suites" $extra_env \
      sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test tsim_probe -- --nocapture \
      2>&1 | tee ".scratch/out/${label}_${gpu}.txt"
  done
  rm -f rust/crates/rime-runtime/tests/tsim_probe.rs

  if [ "$run_mhc_ext" = "1" ]; then
    cp "$RUNNER_TEMP/tsim_probe_mhc_ext.rs" rust/crates/rime-runtime/tests/tsim_probe_mhc_ext.rs
    sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test tsim_probe_mhc_ext --no-run
    for gpu in b300 b200 h100; do
      echo "---- ${label}_ext GPU=$gpu ----"
      NVGPU_LEAN_GPU="$gpu" \
        sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test tsim_probe_mhc_ext -- --nocapture \
        2>&1 | tee ".scratch/out/${label}_ext_${gpu}.txt"
    done
    rm -f rust/crates/rime-runtime/tests/tsim_probe_mhc_ext.rs
  fi
}

run_sha "parent_b2383546b" "origin/main" "all" "" "0"
run_sha "topk_16b5a4aca" "origin/work/rime-topk-radix-refine" "gemm_attn,topk" "TSIM_TOPK_1024=1" "0"
run_sha "chunk_1f37e7766" "origin/work/rime-chunk-state-peak" "gemm_attn,rec" "" "0"
run_sha "mhc_3e2f44a3d" "origin/work/rime-21526-mhc-cuts" "gemm_attn,mhc" "" "1"
run_sha "labrec_3e539e361" "origin/work/rime-lab-recurrence-harvest" "gemm_attn,rec" "" "0"
