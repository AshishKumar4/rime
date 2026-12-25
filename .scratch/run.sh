#!/usr/bin/env bash
# RimeCodingOpus55's attention cycles on emulated GPUs: numerics' attention_for_its_cycles, each launch timed.
set -uo pipefail
mkdir -p .scratch/out
python3 -m venv "$RUNNER_TEMP/cuda"
"$RUNNER_TEMP/cuda/bin/pip" install --quiet --no-deps nvidia-cuda-runtime==13.4.92 nvidia-cuda-crt==13.4.92 \
  nvidia-curand==10.4.4.72 nvidia-cuda-nvcc==13.4.92 nvidia-nccl-cu13==2.32.7 libclang==18.1.1
site=$("$RUNNER_TEMP/cuda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH=$site/nvidia/cu13 DEW_PTXAS=$site/nvidia/cu13/bin/ptxas LIBCLANG_PATH=$site/clang/native NCCL_PATH=$site/nvidia/nccl
( cd "$RUNNER_TEMP" && curl -fsSL --retry 3 -o bundle.tar.gz https://github.com/AshishKumar4/nvgpu-lean/releases/download/bundle-30fae8ccbee7/nvgpu-lean-bundle.tar.gz \
  && echo "864d8944f3c27451538b321c6fec0642b2ed119d808c1235856767321a39c455  bundle.tar.gz" | sha256sum -c - && tar xzf bundle.tar.gz )
sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test numerics --no-run
for gpu in ${GPUS:-h100}; do
  ( export NVGPU_LEAN_GPU=$gpu NVGPU_LEAN_TIMED=rime_attn NVGPU_LEAN_VERBOSE=1
    . "$RUNNER_TEMP/nvgpu-lean/env.sh"
    timeout --signal=KILL 6600 sh tools/rust_toolchain.sh cargo test --manifest-path rust/crates/rime-runtime/Cargo.toml --release --locked --test numerics -- --ignored attention_for_its_cycles --test-threads 1 --nocapture ) 2>&1 \
    | grep -E "^attention rime_attn|nvgpu-lean: launch|test result|panicked" | sed "s/^/$gpu /" | tee -a .scratch/out/cycles.txt
done
exit 0
