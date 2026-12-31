#!/usr/bin/env bash
set -euo pipefail
mkdir -p .scratch/out

BUNDLE_URL="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d023d0bb7290/nvgpu-lean-bundle.tar.gz"
BUNDLE_SHA="987555cb3c26e4f740f520c3dd78081b8e5108177f9fa6cbe795e67905a2803c"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/nvgpu-bundle.tar.gz" "$BUNDLE_URL"
echo "$BUNDLE_SHA  $RUNNER_TEMP/nvgpu-bundle.tar.gz" | sha256sum -c -
mkdir -p "$RUNNER_TEMP/nvgpu-extract"
tar xzf "$RUNNER_TEMP/nvgpu-bundle.tar.gz" -C "$RUNNER_TEMP/nvgpu-extract"
find "$RUNNER_TEMP/nvgpu-extract" -maxdepth 3 > .scratch/out/bundle_ls.txt
ptx_ops_bin=$(find "$RUNNER_TEMP/nvgpu-extract" -type f -name '*ptx*ops*' | head -n1 || true)
if [ -n "$ptx_ops_bin" ] && [ -x "$ptx_ops_bin" ]; then
  "$ptx_ops_bin" > .scratch/out/ptx_ops.json
  wc -l .scratch/out/ptx_ops.json
fi

uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"

# 1. Verify the 3 cbwd_dqdh staged_s tests pass after g_in_header fix.
sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml -p rime-ptx --release --locked --lib -- \
  a_chunks_readouts_pull_back_as_float64_on_every_family \
  step_exponents_eliminate_cumulative_subtraction_loss_across_all_stages \
  whole_fp32_intermediates_match_widened_f32_exactly \
  --nocapture | tee .scratch/out/rec_fix_unit.txt

# 2. Time cfwd_h & cbwd_dqdh bv=64 vs bv=32 on emulated B300 tsim.
export NVGPU_LEAN_GPU=b300
export NVGPU_LEAN_TIMED=rime_rec
export NVGPU_LEAN_VERBOSE=1
. "$RUNNER_TEMP/nvgpu-extract/nvgpu-lean/env.sh"
sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked \
  --test numerics recurrence_chunk_state_cycles -- --ignored --nocapture 2>&1 | tee .scratch/out/tsim_b300.txt
