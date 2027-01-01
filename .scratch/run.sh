#!/usr/bin/env bash
set -euo pipefail

mkdir -p .scratch/out

CUDA_ENV="$RUNNER_TEMP/cuda"
if [ ! -x "$CUDA_ENV/bin/python" ]; then
  uv venv -p 3.12 "$CUDA_ENV"
  uv pip install --python "$CUDA_ENV/bin/python" --no-deps \
    nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
    nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
fi
site=$("$CUDA_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

echo "=== 1. New Rust copies (tools/duplicates.py --base a30d57c0d) ==="
python3 tools/duplicates.py --base a30d57c0d 2>&1 | tee .scratch/out/duplicates.log || echo "DUP_FAIL=$?" | tee -a .scratch/out/duplicates.log

echo "=== 2. Clippy --workspace --all-targets -D warnings ==="
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings 2>&1 | tee .scratch/out/clippy.log || echo "CLIPPY_FAIL=$?" | tee -a .scratch/out/clippy.log

echo "=== 3. cargo test --workspace (all crates, DEW_PTXAS set) ==="
cargo test --manifest-path rust/Cargo.toml --workspace --no-fail-fast 2>&1 | tee .scratch/out/workspace_tests.log || echo "TEST_FAIL=$?" | tee -a .scratch/out/workspace_tests.log

echo "=== SUMMARY ==="
grep -E "DUP_FAIL|CLIPPY_FAIL|TEST_FAIL|test result:|FAILED|^error" .scratch/out/duplicates.log .scratch/out/clippy.log .scratch/out/workspace_tests.log | tail -n 80 | tee .scratch/out/summary.log
if grep -qE "DUP_FAIL|CLIPPY_FAIL|TEST_FAIL" .scratch/out/summary.log; then
  exit 1
fi
