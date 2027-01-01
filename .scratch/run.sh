#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

echo "=== 1. tools/duplicates.py --base d8b25bc1802a25f7cebf0ea70490b71c6413f39c ==="
timeout -k 10 120 python3 tools/duplicates.py --base d8b25bc1802a25f7cebf0ea70490b71c6413f39c | tee .scratch/out/duplicates.log

echo "=== 2. cargo clippy --tests -D warnings ==="
timeout -k 10 600 cargo clippy --manifest-path rust/Cargo.toml \
  -p rime-ptx -p rime-fusion -p rime-xla -p rime-pjrt -p rime-runtime -p rime-pjrt-cuda \
  --tests -- -D warnings 2>&1 | tee .scratch/out/clippy.log

echo "=== 3. rime-fusion full lib tests ==="
timeout -k 10 300 cargo test --manifest-path rust/Cargo.toml -p rime-fusion --lib -- --nocapture 2>&1 | tee .scratch/out/rime_fusion.log

echo "=== 4. rime-xla targeted tests ==="
timeout -k 10 300 cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib \
  rewrite_graph_admitted_skips_declined_composites_without_refusal \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  stage5_plan_seconds_milp_drives_admission_without_mixed_clock_bias \
  stage4_tiled_fused 2>&1 | tee .scratch/out/rime_xla.log

echo "=== 5. rime-pjrt targeted tests ==="
timeout -k 10 300 cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib \
  replay_can_wait_for_a_partially_assembled_stack \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage6_plan_seconds_milp \
  moe_grouped_gmm_fusion_and_composed_origin_propagation 2>&1 | tee .scratch/out/rime_pjrt.log

echo "=== ALL_FAST_VERIFY_OK ===" | tee .scratch/out/summary.txt
