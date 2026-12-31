#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

echo "=== setup CUDA 13.4 + ptxas + nccl + libclang ==="
uv venv -p 3.12 "$RUNNER_TEMP/cuda" > .scratch/out/cuda_setup.log 2>&1
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1 >> .scratch/out/cuda_setup.log 2>&1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
GCC_INC=$(gcc -print-file-name=include)
export BINDGEN_EXTRA_CLANG_ARGS="-isystem $GCC_INC"

echo "=== duplicates ==="
if python3 tools/duplicates.py --base 2c430a6f8 > .scratch/out/duplicates.log 2>&1; then
  echo "PASS duplicates"
else
  tail -n 30 .scratch/out/duplicates.log
  echo "FAIL duplicates"
fi

run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" > ".scratch/out/${name}.log" 2>&1; then
    echo "PASS $name"
  else
    tail -n 45 ".scratch/out/${name}.log"
    echo "FAIL $name"
  fi
}

run_case rime_xla cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib -- \
  stage4_tiled_fused_plans_compiles_prices_and_certifies_cross_template_chains \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  moe_dx_gate_plus_up_uses_inplace_accumulate_and_aliases_dead_buffer

run_case rime_xla_e2e cargo test --manifest-path rust/Cargo.toml -p rime-xla --test boundary_fusion_e2e -- \
  rows_gated_read_gather_row_and_channel_scan_e2e

run_case rime_pjrt cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib -- \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host \
  moe_grouped_gmm_fusion_and_composed_origin_propagation \
  sm90_plus_bf16_scatter_add_stays_native_without_f32_widening_or_workspace \
  overlap_compute_with_exchanges_hides_stall_shadow_pulls_producers_and_honors_cm02_seconds

run_case runtime_sh sh rust/crates/rime-runtime/test.sh

run_case clippy_core cargo clippy --manifest-path rust/Cargo.toml -p rime-ptx -p rime-xla -p rime-pjrt -p rime-runtime --lib -- -D warnings

echo "=== DONE ==="
