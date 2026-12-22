#!/bin/sh
# Tests this crate without a GPU, against a stand-in libcuda built from tests/stand_in_driver.cpp.
# CUDA_TOOLKIT_PATH names a CUDA 13 toolkit (its headers are enough) and DEW_PTXAS a ptxas.
set -eu
cd "$(dirname "$0")"
mkdir -p "${CARGO_TARGET_DIR:=target}/stand-in-driver"
driver=$(cd "$CARGO_TARGET_DIR/stand-in-driver" && pwd)
c++ -std=c++17 -Wall -Wextra -Werror -shared -fPIC -I"$CUDA_TOOLKIT_PATH/include" \
  tests/stand_in_driver.cpp -o "$driver/libcuda.so.1"
export LD_LIBRARY_PATH="$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --locked --lib --test launch
cargo test --locked --doc
