#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$PWD/.scratch/out"
mkdir -p "$OUT_DIR"
base=4dbdcdf73bec7ea48b596fdbfd31939d16095f0d
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
  git fetch --no-tags --depth=2 origin "$GITHUB_SHA" "$base"
  export NVGPU_LEAN_WORKERS=$(nproc)
  export CARGO_TARGET_DIR=$DEW_RUST_HOME/target
fi
tip=$(git rev-parse HEAD^)
workers=${NVGPU_LEAN_WORKERS:?}
echo "base=$base tip=$tip workers=$workers"
uv venv -p 3.12 "$RUNNER_TEMP/ptx"
uv pip install --python "$RUNNER_TEMP/ptx/bin/python" --no-deps nvidia-cuda-nvcc==13.4.92
site=$("$RUNNER_TEMP/ptx/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export CARGO_BUILD_JOBS=$workers RUST_TEST_THREADS=$workers
status=0
sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml --locked -p rime-ptx -p rime-xla -p rime-schedule -p rime-cute --lib --test ptxas_codegen_cert --no-fail-fast -- \
    paired_columns_round_trip packed_tensor_boxes lower_tiled_row_program_vectorizes chained_gemm_four_outputs rows_occupancy_targets rows_cost_features blackwell_pair_and_hopper short_windows planned_gemm_matches planned_recurrence_matches \
    a_linear_rules_gate_rounds a_wy_key_launch the_state_grid_overlaps kda_prescaled_key \
    gated_read_vec16_pipelined batched_and_km_syrk blackwell_syrk_and_batched behavioral_witness_syrk \
    dependent_products_of_different_tiles stores_that_hold_tensor_memory tiled_gemm_program_builders \
    tiled_program_structural_mutations spans_bits_tile_skipping cute_layout_narrow_output \
    stage4_attention_sparse_gqa_packing stage4_decode_supports_65536 stage4_attention_selects_gqa_splits \
    stage4_attention_bwd_r10 gqa_splits_improves_small_batch stage4_attention_autoderives \
    b300_and_h100_causal rows_parity_wave_sinkhorn row_norm_stats_only_fwd \
    hooked_row_norm_fwd collapsed_fwd_and_bwd_formed formed_no_weight_member formed_no_weight_parts \
    mhc_collapsed_formed multi_warp_wpr vectorized_norm_fwd extended_rows_composites \
    stage4_rows_hooks_rms plan_kernel_matches_emit_kernel_abi projection_retains_live_entry unrelated_panels_can_reuse ptxas_accepts_recurrence_steps ptxas_accepts_attention ptxas_accepts_rows ptxas_accepts_specialized_gemm ptxas_accepts_decode >"$OUT_DIR/target.log" 2>&1 || status=$?
grep -A3 -E "^error|panicked at|^test result" "$OUT_DIR/target.log" | cut -c1-380 | tail -42
exit "$status"
