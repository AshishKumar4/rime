#!/usr/bin/env bash
# GemmOpus-6's GEMV cycles on emulated GPUs (row 19817): rime-runtime's decode products, each launch timed.
set -uo pipefail
mkdir -p .scratch/out
python3 -m venv "$RUNNER_TEMP/cuda"
"$RUNNER_TEMP/cuda/bin/pip" install --quiet --no-deps nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 \
  nvidia-curand==10.4.4.72 nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH=$site/nvidia/cu13 DEW_PTXAS=$site/nvidia/cu13/bin/ptxas LIBCLANG_PATH=$site/clang/native NCCL_PATH=$site/nvidia/nccl
( cd "$RUNNER_TEMP" && curl -fsSL --retry 3 -o bundle.tar.gz https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-d7e438246842/nvgpu-lean-bundle.tar.gz \
  && echo "0b60483f795984eb5b76743ea92e83cdf6bd9163f2059ac9b81de2ae86488a90  bundle.tar.gz" | sha256sum -c - && tar xzf bundle.tar.gz )
sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test numerics --no-run
for gpu in ${GPUS:-b200 h100}; do
  ( export NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_TIMED=rime_gemv NVGPU_LEAN_VERBOSE=1
    . "$RUNNER_TEMP/nvgpu-lean/env.sh"
    timeout --signal=KILL 9000 sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test numerics -- --ignored decode_products_for_their_cycles --test-threads 1 --nocapture ) 2>&1 \
    | grep -E "decode product|nvgpu-lean: launch|test result|panicked" | sed "s/^/$gpu /" | tee -a .scratch/out/cycles.txt
done
exit 0
