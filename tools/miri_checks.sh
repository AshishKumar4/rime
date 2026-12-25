#!/bin/sh
# What CI checks with Miri: rime-ffi's tests, rime-xla's C ABI (its only unsafe module), rime-fs's
# (which open files), and rime-pjrt's C API. Pure-safe (#![forbid(unsafe_code)]) modules run natively
# under `cargo test` instead of spending >25 min interpreting CM02 ranking in Miri.
set -eu
sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-ffi --locked
sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-xla --lib --locked -- c_api::
MIRIFLAGS="-Zmiri-disable-isolation" sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-fs --locked
sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-pjrt --lib --locked -- abi::
