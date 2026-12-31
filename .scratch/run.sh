#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/dew/rust/target}"
export CARGO_HOME="${CARGO_HOME:-$HOME/.cache/dew/rust/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.cache/dew/rust/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"

run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" 2>&1 | tee ".scratch/out/${name}.log"; then
    echo "PASS $name"
  else
    echo "FAIL $name"
  fi
}

cd rust
run_case rime_fusion cargo test --locked -p rime-fusion --lib
run_case half_atomic cargo test --locked -p rime-ptx --lib sm90_plus_half_atomic_add
run_case pjrt_bf16_scatter cargo test --locked -p rime-pjrt --lib sm90_plus_bf16_scatter_add
run_case pjrt_overlap cargo test --locked -p rime-pjrt --lib overlap_compute_with_exchanges
run_case pjrt_moe_gmm cargo test --locked -p rime-pjrt --lib moe_grouped_gmm_fusion_and_composed_origin_propagation -- --nocapture
run_case pjrt_prenorm cargo test --locked -p rime-pjrt --lib stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host -- --nocapture
run_case xla_tiled cargo test --locked -p rime-xla --lib stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains -- --nocapture
run_case runtime_sh bash crates/rime-runtime/test.sh
echo "=== DONE ==="
