#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

# 1. Install ptxas + nvdisasm (CUDA 13.4)
python3 tools/ci/setup_env.py --mode test-run
if [ -n "${GITHUB_ENV:-}" ] && [ -f "$GITHUB_ENV" ]; then
  while IFS='=' read -r k v; do
    [ -n "$k" ] && export "$k=$v"
  done < "$GITHUB_ENV"
fi
echo "DEW_PTXAS=${DEW_PTXAS:-unset}" | tee .scratch/out/env.txt
"$DEW_PTXAS" --version | tee -a .scratch/out/env.txt

# 2. Download nvgpu-lean bundle-034570c6c07c and inspect nvgpu-lean-replay / tsim
BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-034570c6c07c/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="1789a458918fd07ebeea9f70ba4c31b7944a396fd9f2d57952d73fae41a87cfe"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
mkdir -p "$RUNNER_TEMP/nvgpu-extract"
tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"
. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
"$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/bin/nvgpu-lean-replay" --help > .scratch/out/replay_help.txt 2>&1 || true
"$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/bin/nvgpu-lean-replay" ptx-ops > .scratch/out/ptx_ops.txt 2> .scratch/out/ptx_ops.err || true
"$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/bin/tsim" --help > .scratch/out/tsim_help.txt 2>&1 || true
cat .scratch/out/replay_help.txt
head -n 60 .scratch/out/ptx_ops.txt
cat .scratch/out/tsim_help.txt

# 3. Run ptxas + SASS + tsim probe on cfwd_h & cbwd_dqdh across sm_80..sm_120a
export NVGPU_LEAN_BUNDLE_DIR="$RUNNER_TEMP/nvgpu-extract/nvgpu-lean"
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --test probe_rec_b300 -- --nocapture | tee .scratch/out/probe_rec.txt
