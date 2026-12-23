#!/bin/sh
# What CI checks with Miri: rime-ffi's and rime-xla's tests, rime-fs's, which open files, and rime-pjrt's C API.
set -eu
sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-ffi -p rime-xla --locked
MIRIFLAGS="-Zmiri-disable-isolation" sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-fs --locked
sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-pjrt --lib --locked -- abi::
