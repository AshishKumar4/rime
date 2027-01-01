#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out/ptx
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

echo "=== 1. Duplicates & Workspace Clippy ==="
python3 tools/duplicates.py --base a30d57c0d 2>&1 | tee .scratch/out/duplicates.log || echo "DUP_FAIL=$?" | tee -a .scratch/out/duplicates.log
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings 2>&1 | tee .scratch/out/clippy.log || echo "CLIPPY_FAIL=$?" | tee -a .scratch/out/clippy.log

echo "=== 2. rime-xla unit tests (stage4_proj/stage4_gemm/stage4_bridge) ==="
cargo test --manifest-path rust/Cargo.toml -p rime-xla --lib 2>&1 | tee .scratch/out/tests_xla.log || echo "XLA_FAIL=$?" | tee -a .scratch/out/tests_xla.log

echo "=== 3. Full 31-shape plan + 10-shape parallel nvgpu-lean timing ==="
cp .scratch/ab_matrix_w2.sh .scratch/ab_run.sh
echo "plan" > .scratch/mode
bash .scratch/ab_run.sh
echo "time" > .scratch/mode
export W2_WORKERS=4
bash .scratch/ab_run.sh

echo "=== SUMMARY ==="
grep -E "FAIL=|test result:|FAILED|^error" .scratch/out/duplicates.log .scratch/out/clippy.log .scratch/out/tests_*.log | tail -n 60 | tee .scratch/out/summary.log
if grep -qE "DUP_FAIL|CLIPPY_FAIL|XLA_FAIL" .scratch/out/summary.log; then
  exit 1
fi
