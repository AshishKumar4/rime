#!/bin/sh
# Kani, the model checker the rust/ crates' proof harnesses run under, at the release pinned here, kept for every
# checkout on this machine, then run on the arguments `cargo kani` takes:
#   sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts --locked
# cargo-kani is built once into tools/rust_toolchain.sh's cargo home with the toolchain rust-toolchain.toml pins, and
# Kani's own bundle (its compiler, CBMC and the nightly it builds harnesses with) is set up once under
# ${DEW_KANI_HOME:-~/.cache/dew/kani}, both under that home's lock. Kani picks its nightly itself, so no toolchain a
# caller names (RUSTUP_TOOLCHAIN) reaches it.
set -eu
kani_version=0.68.0
tools=$(cd "$(dirname "$0")" && pwd)
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
export KANI_HOME="${DEW_KANI_HOME:-$HOME/.cache/dew/kani}"
mkdir -p "$KANI_HOME"
(
  flock 9
  if [ "$("$home/cargo/bin/cargo-kani" --version 2>/dev/null | awk '{print $2}')" != "$kani_version" ]; then
    sh "$tools/rust_toolchain.sh" cargo install -q --locked --force kani-verifier --version "$kani_version"
  fi
  if [ ! -e "$KANI_HOME/kani-$kani_version/toolchain" ]; then
    sh "$tools/rust_toolchain.sh" cargo kani setup
  fi
) 9>"$KANI_HOME/.kani.lock"
export RUSTUP_HOME="$home/rustup" CARGO_HOME="$home/cargo" PATH="$home/cargo/bin:$PATH"
unset RUSTUP_TOOLCHAIN
exec cargo kani "$@"
