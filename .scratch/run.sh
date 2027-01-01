#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

echo "=== 1. duplicates.py ==="
timeout -k 10 120 python3 tools/duplicates.py --base d8b25bc1802a25f7cebf0ea70490b71c6413f39c | tee .scratch/out/duplicates.log

echo "=== 2. clippy --tests -D warnings ==="
timeout -k 10 300 cargo clippy --manifest-path rust/Cargo.toml -p rime-pjrt --tests -- -D warnings 2>&1 | tee .scratch/out/clippy.log

echo "=== 3. stage6 tiled_fused exact parity ==="
timeout -k 10 180 cargo test --manifest-path rust/Cargo.toml -p rime-pjrt --lib -- \
  stage6_recognizes_compiles_and_runs_tiled_fused_gemm_chain_with_exact_parity --nocapture 2>&1 | tee .scratch/out/stage6.log

echo "=== ALL_VERIFY_OK ==="
