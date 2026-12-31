#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

sh tools/aeneas_lean.sh --extract
git diff rust/lean/Generated > .scratch/out/funs.patch
wc -l .scratch/out/funs.patch
sh tools/aeneas_lean.sh --proofs | tee .scratch/out/lean.log

python3 tools/ci/setup_env.py --mode test-run
if [ -n "${GITHUB_ENV:-}" ] && [ -f "$GITHUB_ENV" ]; then
  while IFS='=' read -r k v; do
    [ -n "$k" ] && export "$k=$v"
  done < "$GITHUB_ENV"
fi

BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d023d0bb7290/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="987555cb3c26e4f740f520c3dd78081b8e5108177f9fa6cbe795e67905a2803c"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
mkdir -p "$RUNNER_TEMP/nvgpu-extract"
tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"
. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
if [ -x "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/bin/nvgpu-lean-ptx-ops" ]; then
  "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/bin/nvgpu-lean-ptx-ops" > .scratch/out/ptx_ops.json
  wc -l .scratch/out/ptx_ops.json
fi

sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --test probe_rec_b300 -- --nocapture | tee .scratch/out/probe_rec.txt
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --lib recurrence:: -- --nocapture | tee .scratch/out/rec_unit.txt
