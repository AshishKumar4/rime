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

for f in stage4_ptx_cert.rs tsim_stage4_canon.rs tsim_probe_base.rs tsim_probe_mhc_ext.rs tsim_probe_labrec_ext.rs tsim_probe_rows_new.rs tsim_probe_tile128_ext.rs; do
  cp ".scratch/$f" "$RUNNER_TEMP/$f"
done

. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
export NVGPU_LEAN_TIMED=rime
export NVGPU_LEAN_VERBOSE=1

git fetch origin \
  main \
  work/rime-topk-radix-refine \
  work/rime-21526-mhc-cuts \
  work/rime-chunk-state-peak \
  work/rime-lab-recurrence-harvest \
  work/rime-lab-rows-harvest \
  work/rime-lab-tile128-mxfp8

run_parallel_gpus() {
  local label="$1"
  local manifest="$2"
  local test_name="$3"
  local suites="$4"
  local extra_env="$5"
  local pids=()
  for gpu in b300 b200 h100; do
    (
      echo "---- $label ($test_name) GPU=$gpu ----"
      env NVGPU_LEAN_GPU="$gpu" TSIM_SUITES="$suites" $extra_env \
        sh tools/rust_toolchain.sh cargo test --manifest-path "$manifest" \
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

run_stage4_cert() {
  local label="$1"
  local extra="$2"
  echo "================ S4CERT $label (extra=$extra) ================"
  cp "$RUNNER_TEMP/stage4_ptx_cert.rs" rust/crates/rime-xla/tests/stage4_ptx_cert.rs
  local rc=0
  local spill_env=""
  if [ "$label" = "parent_main" ]; then spill_env="STAGE4_ALLOW_AFF_SPILL=1"; fi
  env STAGE4_EXTRA="$extra" $spill_env sh tools/rust_toolchain.sh cargo test \
    --manifest-path rust/crates/rime-xla/Cargo.toml --release --locked \
    --test stage4_ptx_cert -- --nocapture \
    > ".scratch/out/s4cert_${label}.txt" 2>&1 || rc=$?
  rm -f rust/crates/rime-xla/tests/stage4_ptx_cert.rs
  if [ "$rc" -ne 0 ]; then
    tail -n 80 ".scratch/out/s4cert_${label}.txt"
    return "$rc"
  fi
  grep -E "^S4CERT|FAILED|panicked" ".scratch/out/s4cert_${label}.txt" || true
  grep "^S4CERT canon_" ".scratch/out/s4cert_${label}.txt" | sort > ".scratch/out/canon_hashes_${label}.txt"
}

run_canon_tsim() {
  local label="$1"
  cp "$RUNNER_TEMP/tsim_stage4_canon.rs" rust/crates/rime-pjrt-cuda/tests/tsim_stage4_canon.rs
  sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --release --locked --test tsim_stage4_canon --no-run
  run_parallel_gpus "${label}_canon" "rust/crates/rime-pjrt-cuda/Cargo.toml" "tsim_stage4_canon" "all" ""
  rm -f rust/crates/rime-pjrt-cuda/tests/tsim_stage4_canon.rs
}

probe_branch() {
  local label="$1"
  local ref="$2"
  local s4_extra="$3"
  local suites="$4"
  local extra_test="$5"
  local extra_env="$6"
  local force_canon_tsim="$7"

  echo "================ CHECKOUT $label ($ref @ $(git rev-parse --short "$ref")) ================"
  git checkout -f "$ref"
  mkdir -p .scratch/out

  run_stage4_cert "$label" "$s4_extra"

  local run_canon="$force_canon_tsim"
  if [ "$label" != "parent_main" ]; then
    if diff -u ".scratch/out/canon_hashes_parent_main.txt" ".scratch/out/canon_hashes_${label}.txt" > ".scratch/out/canon_diff_${label}.txt"; then
      echo "CANON_PTX_BLAKE3_DIFF($label vs parent_main): IDENTICAL (27/27 bit-identical PTX + regs)"
    else
      echo "CANON_PTX_BLAKE3_DIFF($label vs parent_main): CHANGED!"
      cat ".scratch/out/canon_diff_${label}.txt"
      run_canon="1"
    fi
  fi

  if [ "$run_canon" = "1" ]; then
    run_canon_tsim "$label"
  fi

  cp "$RUNNER_TEMP/tsim_probe_base.rs" rust/crates/rime-runtime/tests/tsim_probe_base.rs
  sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test tsim_probe_base --no-run
  run_parallel_gpus "$label" "rust/crates/rime-runtime/Cargo.toml" "tsim_probe_base" "$suites" "$extra_env"
  rm -f rust/crates/rime-runtime/tests/tsim_probe_base.rs

  if [ -n "$extra_test" ]; then
    cp "$RUNNER_TEMP/${extra_test}.rs" "rust/crates/rime-runtime/tests/${extra_test}.rs"
    sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test "$extra_test" --no-run
    run_parallel_gpus "${label}_ext" "rust/crates/rime-runtime/Cargo.toml" "$extra_test" "all" "$extra_env"
    rm -f "rust/crates/rime-runtime/tests/${extra_test}.rs"
  fi
}

probe_branch "parent_main"   "origin/main"                        "base"         "topk,mhc,rec,rows_base,bquant" ""                      ""                 "1"
probe_branch "topk"          "origin/work/rime-topk-radix-refine" "topk"         "topk"                          ""                      "TSIM_TOPK_1024=1" "0"
probe_branch "mhc"           "origin/work/rime-21526-mhc-cuts"    "mhc"          "mhc"                           "tsim_probe_mhc_ext"    ""                 "1"
probe_branch "chunk"         "origin/work/rime-chunk-state-peak"  "chunk"        "rec"                           ""                      ""                 "0"
probe_branch "labrec"        "origin/work/rime-lab-recurrence-harvest" "labrec"  "rec"                           "tsim_probe_labrec_ext" ""                 "0"
probe_branch "rows_harvest"  "origin/work/rime-lab-rows-harvest"  "rows_harvest" "rows_base"                     "tsim_probe_rows_new"   ""                 "0"
probe_branch "tile128_mxfp8" "origin/work/rime-lab-tile128-mxfp8" "tile128"      "bquant"                        "tsim_probe_tile128_ext" ""                "0"
