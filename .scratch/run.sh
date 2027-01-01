#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

cargo clean --manifest-path rust/Cargo.toml -p rime-ptx || true

echo "=== 1. rime-xla targeted tests ==="
timeout -k 10 300 cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib -- \
  rewrite_graph_admitted_skips_declined_composites_without_refusal \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  stage5_plan_seconds_milp_drives_admission_without_mixed_clock_bias \
  stage4_tiled_fused 2>&1 | tee .scratch/out/rime_xla.log

echo "=== 2. rime-pjrt targeted tests ==="
timeout -k 10 300 cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib -- \
  replay_can_wait_for_a_partially_assembled_stack \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage6_plan_seconds_milp \
  moe_grouped_gmm_fusion_and_composed_origin_propagation 2>&1 | tee .scratch/out/rime_pjrt.log

echo "=== ALL_FAST_VERIFY_OK ===" | tee .scratch/out/summary.txt
