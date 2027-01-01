#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$(pwd)/.scratch/out"
mkdir -p "$OUT_DIR"

echo "=== 1. cargo test rime-schedule + rime-mosaic-tpu + rime-ptx cute::schedule ==="
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-schedule -p rime-mosaic-tpu -- --nocapture \
  2>&1 | tee "$OUT_DIR/rust_tests.txt" | tail -n 30
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-ptx --lib codegen::cute::schedule::tests::tiled_p2_tma_ring_cycle_ws_gemm_and_fused_dag_e2e \
  2>&1 | tee "$OUT_DIR/ptx_fused.txt" | tail -n 20
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-ptx --lib codegen::cute::schedule::tests::lowers_and_emulates_tiled_flash_attention_fwd_and_bwd \
  2>&1 | tee "$OUT_DIR/ptx_fa.txt" | tail -n 20
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-ptx --lib codegen::cute::schedule::tests::tiled_w2_smem_overlay_bulk_wait_subrole_and_gapped_ts_e2e \
  2>&1 | tee "$OUT_DIR/ptx_w2.txt" | tail -n 20

echo "=== 2. cargo clippy touched crates ==="
sh tools/rust_toolchain.sh cargo clippy --manifest-path rust/Cargo.toml --locked \
  -p rime-schedule -p rime-mosaic-tpu -p rime-ptx -p rime-py --all-targets -- -D warnings \
  2>&1 | tee "$OUT_DIR/clippy.txt" | tail -n 20

echo "=== 3. build rime wheel + verify OpenXLA Mosaic dialect in Python ==="
export UV_LINK_MODE=copy
uv venv -p 3.12 "$RUNNER_TEMP/py"
uv pip install --python "$RUNNER_TEMP/py/bin/python" maturin pytest jax jaxlib
(cd rust/crates/rime-py && "$RUNNER_TEMP/py/bin/maturin" develop --release --locked) \
  2>&1 | tee "$OUT_DIR/maturin.txt" | tail -n 15
"$RUNNER_TEMP/py/bin/pytest" -v tests/test_stage34_codegen.py -k test_schedule_lower_tpu_mlir_verifies_under_mosaic_dialect \
  2>&1 | tee "$OUT_DIR/mosaic_py.txt"
