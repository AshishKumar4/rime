#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

echo "=== 0. Stage CUDA 13.4 headers, ptxas 13.4, NCCL, libclang ==="
uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
"$DEW_PTXAS" --version

echo "=== 1. duplicates.py ==="
timeout -k 10 120 python3 tools/duplicates.py --base c5213cda7a38122fc430665c71431ddde9fecb43 2>&1 | tee .scratch/out/duplicates.log

echo "=== 2. clippy workspace --all-targets -D warnings ==="
CARGO_BUILD_WARNINGS=deny timeout -k 10 600 sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/Cargo.toml --all-targets --locked --keep-going 2>&1 | tee .scratch/out/clippy.log

echo "=== 3. clippy rime-runtime + rime-pjrt-cuda -D warnings ==="
CARGO_BUILD_WARNINGS=deny timeout -k 10 300 sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/crates/rime-runtime/Cargo.toml --all-targets --locked 2>&1 | tee -a .scratch/out/clippy.log
CARGO_BUILD_WARNINGS=deny timeout -k 10 300 sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/crates/rime-pjrt-cuda/Cargo.toml --all-targets --locked 2>&1 | tee -a .scratch/out/clippy.log

echo "=== 4. rime-schedule + rime-fusion tests ==="
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml \
  -p rime-schedule -p rime-fusion --lib --locked 2>&1 | tee .scratch/out/schedule_fusion.log

echo "=== 5. rime-ptx targeted tests ==="
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml \
  -p rime-ptx --lib --locked -- \
  dynamic_work_binding_gates_idle_ctas_and_preserves_cluster_uniformity \
  tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e \
  sm90_plus_half_atomic_add_emits_vectorized_noftz_and_matches_exact_semantics \
  codegen::loops::tests:: 2>&1 | tee .scratch/out/rime_ptx.log

echo "=== 6. rime-xla targeted tests ==="
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml \
  -p rime-xla --lib --locked -- \
  stage4_tiled_fused \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  stage5_plan_seconds_milp_drives_admission_without_mixed_clock_bias \
  rewrite_graph_admitted_skips_declined_composites_without_refusal 2>&1 | tee .scratch/out/rime_xla.log

echo "=== 7. rime-pjrt targeted tests ==="
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml \
  -p rime-pjrt --lib --locked -- \
  folds_constant_selector_cases_clamped_switch_and_zero_trip_while_with_exact_parity \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage6_plan_seconds_milp \
  moe_grouped_gmm_fusion_and_composed_origin_propagation \
  replay_can_wait_for_a_partially_assembled_stack \
  uses_pdl 2>&1 | tee .scratch/out/rime_pjrt.log

echo "=== 8. rime-runtime/test.sh (CUDA 13.4 stand-in driver + rime-pjrt-cuda) ==="
timeout -k 10 420 sh rust/crates/rime-runtime/test.sh 2>&1 | tee .scratch/out/rime_runtime.log

echo "=== ALL_WATERFALL_RUST_CHECKS_OK ==="
