#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
export PATH="$HOME/.cache/dew/rust/cargo/bin:$HOME/.elan/bin:$PATH"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"
echo "=== 1. Targeted Rust behavioral test ==="
cargo test --manifest-path rust/Cargo.toml -p rime-ptx blackwell_wide_n_2subtile_and_swapped_ab_4x1_exact -- --nocapture 2>&1 | tee .scratch/out/rust_test.log
echo "=== 2. Aeneas extraction ==="
sh tools/aeneas_lean.sh --extract 2>&1 | tee .scratch/out/extract.log
git diff rust/lean/Generated/ > .scratch/out/funs.patch
echo "funs.patch lines: $(wc -l < .scratch/out/funs.patch)"
echo "=== 3. Lean build Legalize + Gemm ==="
(cd rust/lean && lake build Rime.Ptx.Legalize 2>&1) | tee .scratch/out/legalize.log
(cd rust/lean && lake build Rime.Ptx.Gemm 2>&1) | tee .scratch/out/gemm.log || true
