#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$(pwd)/.scratch/out"
mkdir -p "$OUT_DIR"

echo "=== 1. cargo test rime-schedule + rime-mosaic-tpu ==="
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml --release --locked \
  -p rime-schedule -p rime-mosaic-tpu -- --nocapture \
  2>&1 | tee "$OUT_DIR/rust_tests.txt" | tail -n 30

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
