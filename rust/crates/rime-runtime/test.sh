#!/bin/sh
# Tests this crate without a GPU, against a stand-in libcuda built from tests/stand_in_driver.cpp.
# CUDA_TOOLKIT_PATH names a CUDA 13 toolkit (its headers are enough), DEW_PTXAS a ptxas and NCCL_PATH an NCCL,
# with include/nccl.h and lib/libnccl.so.2.
set -eu
cd "$(dirname "$0")"
mkdir -p "${CARGO_TARGET_DIR:=target}/stand-in-driver"
driver=$(cd "$CARGO_TARGET_DIR/stand-in-driver" && pwd)
# nccl.h includes these for device code, which there is none of here. They would need more of the toolkit.
mkdir -p "$driver/empty"
for header in cuda_fp16.h cuda_bf16.h cuda_fp8.h; do : > "$driver/empty/$header"; done
c++ -std=c++17 -Wall -Wextra -Werror -shared -fPIC \
  -I"$driver/empty" -I"$CUDA_TOOLKIT_PATH/include" -I"$NCCL_PATH/include" \
  tests/stand_in_driver.cpp -o "$driver/libcuda.so.1"
# One library is both.
ln -sf libcuda.so.1 "$driver/libnccl.so.2"
LD_LIBRARY_PATH="$NCCL_PATH/lib" cargo test --locked --test real_nccl -- --ignored
export LD_LIBRARY_PATH="$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --locked --lib --test launch
cargo test --locked --doc
# The PJRT plugin on several devices. The stand-in runs no kernels, so its tests are of programs that need none: those
# that need devices that run (`running`) run on nvgpu-lean's devices.
cargo test --locked --manifest-path ../rime-pjrt-cuda/Cargo.toml --lib -- --ignored --skip running::
