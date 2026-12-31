#!/usr/bin/env bash
set -euo pipefail
ROOT="$(pwd)"
OUT="$ROOT/.scratch/out"
mkdir -p "$OUT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/dew/rust/target}"
export CARGO_HOME="${CARGO_HOME:-$HOME/.cache/dew/rust/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.cache/dew/rust/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"

# Print exact region_saved_seconds diagnostics transiently (never committed to branch).
python3 - <<'PY'
p = "rust/crates/rime-fusion/src/lib.rs"
s = open(p).read()
needle = "            let exact_saved = (base_s + raw_s) - fused_s;\n            if exact_saved.is_finite() {"
repl = """            let exact_saved = (base_s + raw_s) - fused_s;
            if std::env::var_os("RIME_DBG_SCORE").is_some() {
                let mnames: Vec<_> = members.iter().map(|r| r.composite_name.as_str()).collect();
                let bnames: Vec<_> = base_reps.iter().map(|r| r.composite_name.as_str()).collect();
                eprintln!("[SCORE] members={mnames:?} bases={bnames:?} raw_n={} base_us={:.3} raw_us={:.3} fused_us={:.3} exact_us={:.3} fb_us={:.3}",
                    raw_nodes.len(), base_s * 1e6, raw_s * 1e6, fused_s * 1e6, exact_saved * 1e6, dram_fallback * 1e6);
            }
            if exact_saved.is_finite() {"""
assert needle in s
open(p, "w").write(s.replace(needle, repl, 1))
PY

run_case() {
  local name="$1"; shift
  echo "=== $name ==="
  if "$@" 2>&1 | tee "$OUT/${name}.log"; then
    echo "PASS $name"
  else
    echo "FAIL $name"
  fi
}

cd "$ROOT/rust"
run_case rime_fusion cargo test --locked -p rime-fusion --lib
run_case half_atomic cargo test --locked -p rime-ptx --lib sm90_plus_half_atomic_add
run_case pjrt_bf16_scatter cargo test --locked -p rime-pjrt --lib sm90_plus_bf16_scatter_add
run_case pjrt_overlap cargo test --locked -p rime-pjrt --lib overlap_compute_with_exchanges
RIME_DBG_SCORE=1 run_case xla_tiled cargo test --locked -p rime-xla --lib stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains -- --nocapture
RIME_DBG_SCORE=1 run_case pjrt_prenorm cargo test --locked -p rime-pjrt --lib stage5_col_factorized_shared_transpose_and_prenorm_add_splice_and_match_host -- --nocapture
RIME_DBG_SCORE=1 run_case pjrt_moe_gmm cargo test --locked -p rime-pjrt --lib moe_grouped_gmm_fusion_and_composed_origin_propagation -- --nocapture
echo "=== DONE ==="
