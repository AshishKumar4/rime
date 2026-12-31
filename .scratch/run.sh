#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

# 1. Install ptxas + nvdisasm (CUDA 13.4)
python3 tools/ci/setup_env.py --mode test-run
export DEW_PTXAS="$HOME/.cache/dew/rust/ptxas"
# setup_env writes DEW_PTXAS into GITHUB_ENV; resolve from there if present
if [ -n "${GITHUB_ENV:-}" ] && [ -f "$GITHUB_ENV" ]; then
  while IFS='=' read -r k v; do
    [ -n "$k" ] && export "$k=$v"
  done < "$GITHUB_ENV"
fi
echo "DEW_PTXAS=${DEW_PTXAS:-unset}" | tee .scratch/out/env.txt
"$DEW_PTXAS" --version | tee -a .scratch/out/env.txt

# 2. Download nvgpu-lean bundle-034570c6c07c and inspect binaries + ptx-ops (Row 19611)
BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-034570c6c07c/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="1789a458918fd07ebeea9f70ba4c31b7944a396fd9f2d57952d73fae41a87cfe"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
mkdir -p "$RUNNER_TEMP/nvgpu-extract"
tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"
find "$RUNNER_TEMP/nvgpu-extract" -maxdepth 3 -ls | tee .scratch/out/bundle_files.txt
if [ -f "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh" ]; then
  cat "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh" | tee .scratch/out/bundle_env.txt
fi
PTX_OPS_BIN=$(find "$RUNNER_TEMP/nvgpu-extract" -type f -name '*ptx-ops*' -o -name '*ptx_ops*' | head -n 1 || true)
if [ -n "$PTX_OPS_BIN" ]; then
  echo "PTX_OPS_BIN=$PTX_OPS_BIN" | tee -a .scratch/out/env.txt
  "$PTX_OPS_BIN" > .scratch/out/ptx_ops.json 2> .scratch/out/ptx_ops.err || true
  head -n 80 .scratch/out/ptx_ops.json
  wc -l .scratch/out/ptx_ops.json .scratch/out/ptx_ops.err
fi

# 3. Run ptxas + SASS probe on cfwd_h & cbwd_dqdh across sm_80..sm_120a
export NVGPU_LEAN_BUNDLE_DIR="$RUNNER_TEMP/nvgpu-extract/nvgpu-lean"
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --test probe_rec_b300 -- --nocapture | tee .scratch/out/probe_rec.txt
