#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out
echo "=== 1. Aeneas extraction ==="
sh tools/aeneas_lean.sh --extract > .scratch/out/extract.log 2>&1
git diff rust/lean/Generated > .scratch/out/funs.patch
echo "funs.patch lines: $(wc -l < .scratch/out/funs.patch)"
echo "=== 2. Lean proofs + Rime.Audit ==="
sh tools/aeneas_lean.sh --proofs --check > .scratch/out/proofs.log 2>&1 || { tail -n 120 .scratch/out/proofs.log; exit 1; }
echo "Lean proofs + audit GREEN!"
echo "=== 3. Behavioral exact test ==="
cargo test --manifest-path rust/Cargo.toml -p rime-ptx blackwell_wide_n_2subtile_and_swapped_ab_4x1_exact -- --nocapture > .scratch/out/rust_test.log 2>&1 || { tail -n 80 .scratch/out/rust_test.log; exit 1; }
tail -n 20 .scratch/out/rust_test.log
