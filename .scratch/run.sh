#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="$PWD/.scratch/out"
mkdir -p "$OUT_DIR"
base=4dbdcdf73bec7ea48b596fdbfd31939d16095f0d
if [[ ${GITHUB_ACTIONS:-} == true ]]; then
  git fetch --no-tags --depth=2 origin "$GITHUB_SHA" "$base"
  export NVGPU_LEAN_WORKERS=$(nproc)
  export CARGO_TARGET_DIR=$DEW_RUST_HOME/target
fi
tip=$(git rev-parse HEAD^)
workers=${NVGPU_LEAN_WORKERS:?}
echo "base=$base tip=$tip workers=$workers"
uv venv -p 3.12 "$RUNNER_TEMP/ptx"
uv pip install --python "$RUNNER_TEMP/ptx/bin/python" --no-deps nvidia-cuda-nvcc==13.4.92 nvidia-cuda-nvdisasm==13.4.92
site=$("$RUNNER_TEMP/ptx/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export DEW_NVDISASM="$site/nvidia/cu13/bin/nvdisasm"
"$DEW_NVDISASM" --version
export RIME_AUDIT=1
export CARGO_BUILD_JOBS=$workers RUST_TEST_THREADS=$workers
export REAL_DIS="$DEW_NVDISASM"
export DIAG="$OUT_DIR"
cat > "$RUNNER_TEMP/show" <<'CAP'
#!/bin/bash
set -euo pipefail
f="$DIAG/kernel-$$.sass"
"$REAL_DIS" "$@" > "$f"
cat "$f"
if ! grep -q 'rime_chained' "$f"; then rm "$f"; fi
CAP
chmod +x "$RUNNER_TEMP/show"
export DEW_NVDISASM="$RUNNER_TEMP/show"
sh tools/rust_toolchain.sh cargo test --release --manifest-path rust/Cargo.toml --locked -p rime-ptx --test ptxas_codegen_cert -- ptxas_accepts_specialized_gemm --nocapture >"$OUT_DIR/target.log" 2>&1
