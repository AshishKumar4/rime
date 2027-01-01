#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
export CARGO_HOME="$HOME/.cache/dew/rust/cargo"
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup"
export CARGO_TARGET_DIR="$HOME/.cache/dew/rust/target"
mkdir -p .scratch/out

uv venv -p 3.12 "$RUNNER_TEMP/cuda"
uv pip install --python "$RUNNER_TEMP/cuda/bin/python" --no-deps \
  nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 nvidia-curand==10.4.4.72 \
  nvidia-cuda-nvcc==13.4.92 nvidia-cuda-nvdisasm==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export DEW_PTXAS="$site/nvidia/cu13/bin/ptxas"
export NVDISASM="$site/nvidia/cu13/bin/nvdisasm"
export LIBCLANG_PATH="$site/clang/native"
export NCCL_PATH="$site/nvidia/nccl"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

SHA=$(git rev-parse --short=9 HEAD~1)
echo "=== STEP 1 VERIFY ($SHA) ===" | tee .scratch/out/summary.txt

cargo clippy --manifest-path rust/Cargo.toml -p rime-schedule -p rime-mosaic-tpu -p rime-ptx -p rime-xla --tests -- -D warnings 2>&1 | tee .scratch/out/clippy.log
cargo test --release --manifest-path rust/Cargo.toml -p rime-schedule -p rime-mosaic-tpu --lib 2>&1 | tee .scratch/out/sched_tpu_unit.log
cargo test --release --manifest-path rust/Cargo.toml -p rime-ptx --lib cute::schedule:: 2>&1 | tee .scratch/out/cute_sched_unit.log
cargo test --release --manifest-path rust/Cargo.toml -p rime-ptx --lib attention:: 2>&1 | tee .scratch/out/ptx_attn_unit.log

BUNDLE="https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-a3c3bfd40c50/nvgpu-lean-bundle.tar.gz"
SHA256="1b99e65a4a54070438772c6418600dba3643ccc4b4fe01fefce4dcd12515303b"
curl -fsSL --retry 3 -o "$RUNNER_TEMP/bundle.tar.gz" "$BUNDLE"
echo "$SHA256  $RUNNER_TEMP/bundle.tar.gz" | sha256sum -c -
tar xzf "$RUNNER_TEMP/bundle.tar.gz" -C "$RUNNER_TEMP"
. "$RUNNER_TEMP/nvgpu-lean/env.sh"

export NVGPU_LEAN_ARCH=sm_103a
export NVGPU_LEAN_WORKERS=4
export RIME_PTXAS_VERBOSE=1
cargo test --release --manifest-path rust/Cargo.toml -p rime-runtime --test numerics \
  attention::blackwell_packed_sparse_gqa_and_pair_d256_3k2v_match_fp64 -- --exact --nocapture 2>&1 | tee .scratch/out/b300_ws_dq_fp64.log
cargo test --release --manifest-path rust/Cargo.toml -p rime-runtime --test numerics \
  attention::attention_goes_back_at_the_planners_tiles -- --exact --nocapture 2>&1 | tee .scratch/out/b300_bwd_tiles_fp64.log
NVGPU_LEAN_ARCH=sm_90a cargo test --release --manifest-path rust/Cargo.toml -p rime-runtime --test numerics \
  attention::attention_goes_back_at_the_planners_tiles -- --exact --nocapture 2>&1 | tee .scratch/out/h100_bwd_tiles_fp64.log
cargo test --release --manifest-path rust/Cargo.toml -p rime-ptx --test ptxas_codegen_cert \
  ptxas_accepts_attention -- --exact --nocapture 2>&1 | tee .scratch/out/ptxas_attn_cert.log

echo "=== STEPS 1+2+4 VERIFY GREEN ($SHA) ===" | tee -a .scratch/out/summary.txt
