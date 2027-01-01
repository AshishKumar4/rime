#!/usr/bin/env bash
set -uo pipefail
REPO_PWD="$(pwd)"
OUT_DIR="$REPO_PWD/.scratch/out"
mkdir -p "$OUT_DIR"
ulimit -n "$(ulimit -Hn)" || true

PARENT_SHA="4dbdcdf73"
echo "=== Track E Wave 1: duplicates + rime_auditor + clippy + rime-ptx full tests + Lean 4 proofs ==="
echo "cores=$(nproc) head=$(git rev-parse --short HEAD~1)"

# 0. Start Lean 4 proof check in background in parallel with Rust build/tests!
(
  keep="${RIME_SCRATCH_CACHE:?}/lean-rime-ptx-opt"
  mkdir -p "$keep/verify" "$keep/build" "$REPO_PWD/rust/lean/.lake"
  export DEW_VERIFY_HOME="$keep/verify"
  rm -rf "$REPO_PWD/rust/lean/.lake/build"
  mv "$keep/build" "$REPO_PWD/rust/lean/.lake/build"
  trap 'rm -rf "$keep/build"; mv "$REPO_PWD/rust/lean/.lake/build" "$keep/build" 2>/dev/null || true' EXIT
  t0=$(date +%s)
  sh tools/aeneas_lean.sh --proofs > "$OUT_DIR/lean.txt" 2>&1
  st=$?
  echo "LEAN_STATUS=$st ELAPSED=$(( $(date +%s) - t0 ))s" > "$OUT_DIR/lean_status.txt"
  exit $st
) &
LEAN_PID=$!

# 1. Duplicates check
python3 tools/duplicates.py --base "$PARENT_SHA" > "$OUT_DIR/duplicates.txt" 2>&1
DUP_ST=$?
echo "--- duplicates (exit=$DUP_ST) ---"
cat "$OUT_DIR/duplicates.txt"

# 2. Install CUDA 13.4 ptxas for full rime-ptx tests
export UV_LINK_MODE=copy
if [ ! -x "$RUNNER_TEMP/cuda/bin/python" ]; then
  uv venv -p 3.12 "$RUNNER_TEMP/cuda" > "$OUT_DIR/uv_setup.txt" 2>&1
  uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
    nvidia-cuda-nvcc==13.4.92 nvidia-cuda-runtime==13.4.92 >> "$OUT_DIR/uv_setup.txt" 2>&1
fi
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export PATH="$site/nvidia/cu13/bin:$PATH"
"$DEW_PTXAS" --version | head -n 2

# 3. rime_auditor minimal check
sh tools/rust_toolchain.sh cargo rustc --manifest-path rust/Cargo.toml -p rime-ptx --lib --profile check --locked -- \
  --cfg rime_auditor -A warnings > "$OUT_DIR/auditor.txt" 2>&1
AUD_ST=$?
echo "--- rime_auditor (exit=$AUD_ST) ---"
if [ "$AUD_ST" -ne 0 ]; then tail -n 60 "$OUT_DIR/auditor.txt"; fi

# 4. Clippy with warnings denied on rime-ptx (all targets)
CARGO_BUILD_WARNINGS=deny sh tools/rust_toolchain.sh cargo clippy \
  --manifest-path rust/Cargo.toml -p rime-ptx --all-targets --release --locked --keep-going \
  > "$OUT_DIR/clippy.txt" 2>&1
CLIPPY_ST=$?
echo "--- clippy (exit=$CLIPPY_ST) ---"
if [ "$CLIPPY_ST" -ne 0 ]; then tail -n 120 "$OUT_DIR/clippy.txt"; fi

# 5. Full rime-ptx unit & protocol tests with RIME_AUDIT=1
TEST_ST=1
if [ "$CLIPPY_ST" -eq 0 ] || grep -q "warning:" "$OUT_DIR/clippy.txt"; then
  RIME_AUDIT=1 sh tools/rust_toolchain.sh cargo test \
    --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --no-fail-fast \
    > "$OUT_DIR/rime_ptx_test.txt" 2>&1
  TEST_ST=$?
  echo "--- rime-ptx tests (exit=$TEST_ST) ---"
  grep -E "^test result:|FAILED|panicked at" "$OUT_DIR/rime_ptx_test.txt" | head -n 120
  if [ "$TEST_ST" -ne 0 ]; then
    echo "--- failure tail ---"
    tail -n 120 "$OUT_DIR/rime_ptx_test.txt"
  fi
fi

# 6. Wait for Lean 4 proofs
wait "$LEAN_PID"
LEAN_ST=$?
echo "--- lean proofs (exit=$LEAN_ST) ---"
cat "$OUT_DIR/lean_status.txt" 2>/dev/null || true
grep -nE "error|warning|axiom-clean|sorry|Rime\.Ptx\.Opt" "$OUT_DIR/lean.txt" | head -n 100
if [ "$LEAN_ST" -ne 0 ]; then
  tail -n 60 "$OUT_DIR/lean.txt"
fi

echo "SUMMARY: dup=$DUP_ST auditor=$AUD_ST clippy=$CLIPPY_ST test=$TEST_ST lean=$LEAN_ST"
if [ "$DUP_ST" -ne 0 ] || [ "$AUD_ST" -ne 0 ] || [ "$CLIPPY_ST" -ne 0 ] || [ "$TEST_ST" -ne 0 ] || [ "$LEAN_ST" -ne 0 ]; then
  exit 1
fi
exit 0
