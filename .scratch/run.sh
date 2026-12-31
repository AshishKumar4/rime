#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
cd rust
ls -la "$HOME/.cache/dew/rust/highs" > ../.scratch/out/highs_dir.txt 2>&1 || true

run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" > "../.scratch/out/${name}.log" 2>&1; then
    echo "PASS $name"
  else
    tail -n 35 "../.scratch/out/${name}.log"
    echo "FAIL $name"
  fi
}

run_case xla_shard1 cargo test -p rime-xla --lib sm103a_raw_unaligned
run_case xla_gather_row cargo test -p rime-xla --lib rows_gated_read_gather_row_and_channel_scan_e2e
run_case fusion_nofeat cargo test -p rime-fusion --lib --no-default-features -- plan_seconds_milp_competes_adjacent_gemms_and_rejects_slower_hook batched_dot_and_global_region_ranking row_hook_fusion_covers_gated_read_bwd_forward_epilogues_and_stream_mix_squares

RIME_DBG_COST=1 run_case xla_tiled cargo test -p rime-xla --lib stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains -- --nocapture
RIME_DBG_COST=1 run_case pjrt_prenorm cargo test -p rime-pjrt --lib stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host -- --nocapture
RIME_DBG_COST=1 run_case pjrt_moe_gmm cargo test -p rime-pjrt --lib moe_grouped_gmm_fusion_and_composed_origin_propagation -- --nocapture
echo "=== DONE ==="
