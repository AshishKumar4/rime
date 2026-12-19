#!/bin/sh
# Miri, the interpreter that checks rust/'s unsafe code for undefined behaviour, on the nightly pinned here, kept for
# every checkout on this machine, then run on the arguments `cargo miri` takes:
#   sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-ffi
# The nightly, with its miri and rust-src components, is installed once into tools/rust_toolchain.sh's rustup home,
# and miri's own sysroot built once, under that home's lock; the stable toolchain rust-toolchain.toml pins is never
# the one it runs.
set -eu
nightly=nightly-2026-08-21
tools=$(cd "$(dirname "$0")" && pwd)
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
mkdir -p "$home"
(
  flock 9
  if [ ! -f "$home/.miri-$nightly" ]; then
    sh "$tools/rust_toolchain.sh" rustup toolchain install --no-self-update --profile minimal \
      --component miri,rust-src "$nightly"
    sh "$tools/rust_toolchain.sh" cargo "+$nightly" miri setup
    : > "$home/.miri-$nightly"
  fi
) 9>"$home/.miri.lock"
export RUSTUP_HOME="$home/rustup" CARGO_HOME="$home/cargo" PATH="$home/cargo/bin:$PATH"
unset RUSTUP_TOOLCHAIN
exec cargo "+$nightly" miri "$@"
