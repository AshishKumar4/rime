#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
PARENT_SHA="d5ca11ede5e3e2a584538cc429c32b6c54dbab13"
python3 tools/duplicates.py --base "$PARENT_SHA" 2>&1 | tee .scratch/out/duplicates.log
CARGO_BUILD_WARNINGS=deny timeout -k 10 420 sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/Cargo.toml --all-targets --locked 2>&1 | tee .scratch/out/clippy.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-fusion --lib --locked 2>&1 | tee .scratch/out/t_fusion.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-pjrt --lib --locked -- \
  stage6_recognizes_and_runs_gather_row_with_exact_parity \
  what_rime_recognizes_runs_as_its_kernel \
  stage6_unified_milp_tiled_lowering_and_batch_summed_dot \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity \
  stage6_plan_seconds_milp \
  moe_grouped_gmm_fusion_and_composed_origin_propagation --nocapture 2>&1 | tee .scratch/out/t_pjrt.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-xla --lib --locked -- \
  stage5_cross_template_boundary_fusion_complete_e2e \
  stage4_tiled_fused \
  stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains \
  stage5_plan_seconds_milp_drives_admission_without_mixed_clock_bias \
  rewrite_graph_admitted_skips_declined_composites_without_refusal 2>&1 | tee .scratch/out/t_xla_lib.log
timeout -k 10 300 sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release \
  -p rime-xla --test boundary_fusion_e2e --locked 2>&1 | tee .scratch/out/t_bf.log
echo "ALL_5_FIXED_AND_GREEN" | tee .scratch/out/summary.txt
