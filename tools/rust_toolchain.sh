#!/bin/sh
# Runs its arguments with the Rust toolchain the checkout's rust-toolchain.toml pins, kept for every checkout on
# this machine under ${DEW_RUST_HOME:-~/.cache/dew/rust}:
#   sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml
# rustup is a pinned release whose bytes hash to the sha256 named here; it and the pinned channel are installed once,
# under the home's lock, and found there after. cargo's target directory is kept there too (CARGO_TARGET_DIR, unless
# the caller names one), so the dependencies a build compiled are compiled once a machine.
set -eu
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
rustup_version=1.29.3
case $(uname -m) in
  x86_64) triple=x86_64-unknown-linux-gnu sha=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55 ;;
  aarch64) triple=aarch64-unknown-linux-gnu sha=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282 ;;
  *) echo "rust_toolchain.sh: no rustup pinned for $(uname -m)" >&2; exit 2 ;;
esac
mkdir -p "$home"
export RUSTUP_HOME="$home/rustup" CARGO_HOME="$home/cargo" PATH="$home/cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$home/target}"
(
  flock 9
  if [ ! -x "$CARGO_HOME/bin/rustup" ]; then
    curl -fsSL --retry 3 -o "$home/rustup-init" \
      "https://static.rust-lang.org/rustup/archive/$rustup_version/$triple/rustup-init"
    if ! echo "$sha  $home/rustup-init" | sha256sum -c --quiet -; then
      echo "rust_toolchain.sh: rustup-init $rustup_version does not hash to $sha" >&2
      rm -f "$home/rustup-init"
      exit 1
    fi
    chmod +x "$home/rustup-init"
    "$home/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain none
    rm "$home/rustup-init"
    rustup -q set auto-self-update disable 2>/dev/null
  fi
  # The channel rust-toolchain.toml pins, with its profile and components, installed where it is not yet; what
  # rustup said is shown only where it failed.
  if ! said=$(rustup toolchain install --no-self-update 2>&1); then
    echo "$said" >&2
    exit 1
  fi
) 9>"$home/.lock"
exec "$@"
