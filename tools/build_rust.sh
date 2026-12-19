#!/bin/sh
# Puts rust/'s Python extension (rime-py's cdylib, _rime.abi3.so) where this checkout imports it, from the root:
#   sh tools/build_rust.sh
# The build is keyed by what it is made of: rust/ as the checkout holds it (in git, its blobs and any change the
# working tree makes to them), rust-toolchain.toml's text, the flags cargo hands rustc from the environment, this
# machine's architecture and the abi3-py312 ABI, so a commit that leaves rust/ alone builds nothing. A key built is kept on this machine (~/.cache/dew/rust-artifacts)
# and, where DEW_RUST_ARTIFACTS names a store every machine of a fleet reads (the train CI's shared filesystem),
# there: a machine that lacks it copies it in, and one that builds it puts it there.
# A build is this machine's only one at a time, in one source directory and one target directory kept across
# checkouts (DEW_RUST_HOME's), so cargo recompiles only the crates whose files changed. No checkout holds rust/:
# nothing to do.
#
# DEW_RUST_GLIBC, a glibc version: the extension links against that glibc's symbols alone, through zig's linker
# (cargo-zigbuild, which the caller puts on PATH with zig), so a wheel carrying it runs wherever that glibc or a
# later one does, not only where the machine that built it does (tools/ci/package.sh's wheel: 2.28).
set -eu
[ -d rust ] || exit 0
crate=rime-py
library=_rime
extension=$library.abi3.so
destination=${DEW_RUST_DESTINATION:-src}/$extension
tools=$(cd "$(dirname "$0")" && pwd)
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
target=$(realpath -m "${CARGO_TARGET_DIR:-$home/target}")

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  described() {
    git ls-files -s -- rust
    git diff HEAD -- rust
    git ls-files -z --others --exclude-standard -- rust | xargs -0r sha256sum
  }
else
  described() {
    find rust -type f ! -path 'rust/target/*' -print0 | sort -z | xargs -0r sha256sum
  }
fi
key=$({
  described
  cat rust-toolchain.toml 2>/dev/null || true
  if [ -f licenses/highs-LICENSE ]; then
    printf 'highs-license='
    sha256sum licenses/highs-LICENSE
  else
    echo 'highs-license=MISSING'
  fi
  printf 'RUSTFLAGS=%s\nCARGO_ENCODED_RUSTFLAGS=%s\n' "${RUSTFLAGS:-}" "${CARGO_ENCODED_RUSTFLAGS:-}"
  uname -m
  echo abi3-py312
  echo "glibc=${DEW_RUST_GLIBC:-}"
} | sha256sum | cut -c1-32)
kept=$HOME/.cache/dew/rust-artifacts/$key

copied() {  # source destination: whole or not at all, by a file of its own beside it (copies race)
  mkdir -p "$(dirname "$2")"
  part=$(mktemp "$2.XXXXXX")
  cp "$1" "$part"
  chmod 644 "$part"
  mv "$part" "$2"
}

if [ ! -f "$kept/$extension" ]; then
  if [ -n "${DEW_RUST_ARTIFACTS:-}" ] && [ -f "$DEW_RUST_ARTIFACTS/$key/$extension" ]; then
    copied "$DEW_RUST_ARTIFACTS/$key/$extension" "$kept/$extension"
  else
    # The store is a network filesystem, whose calls (a close flushing a copy) can hang past any signal: the
    # machine's lock (8) is held over the local build alone, which opens nothing of the store, and the store
    # takes the build after its release, whole by its own rename (`copied`). No lock of the store's is held
    # with the machine's, so no checkout (one before this order among them) waits on one while holding the
    # other; machines lacking a key build it each.
    mkdir -p "$home/src"
    (
      flock 8
      # Built while this waited for the lock, by a build of the same key: nothing to do.
      [ ! -f "$kept/$extension" ] || exit 0
      # The checkout's sources into the kept source directory, a file rewritten only where its bytes differ
      # (an unchanged file keeps its time there), so cargo's fingerprints see only what changed.
      python3 "$tools/sync_tree.py" rust "$home/src/rust" --except target
      if [ -f rust-toolchain.toml ]; then
        cp rust-toolchain.toml "$home/src/rust-toolchain.toml"
      fi
      if [ -f licenses/highs-LICENSE ]; then
        mkdir -p "$home/src/licenses"
        if [ ! -f "$home/src/licenses/highs-LICENSE" ] || ! cmp -s licenses/highs-LICENSE "$home/src/licenses/highs-LICENSE"; then
          rm -f "$home/src/licenses/highs-LICENSE"
          cp licenses/highs-LICENSE "$home/src/licenses/highs-LICENSE"
        fi
      else
        rm -f "$home/src/licenses/highs-LICENSE"
      fi
      set -- -q --release --locked --manifest-path rust/Cargo.toml -p "$crate"
      if [ -n "${DEW_RUST_GLIBC:-}" ]; then
        triple=$(uname -m)-unknown-linux-gnu
        set -- zigbuild "$@" --target "$triple.$DEW_RUST_GLIBC"
        built=$target/$triple/release/lib$library.so
      else
        set -- build "$@"
        built=$target/release/lib$library.so
      fi
      (cd "$home/src" && CARGO_TARGET_DIR=$target sh "$tools/rust_toolchain.sh" cargo "$@")
      copied "$built" "$kept/$extension"
    ) 8>"$home/.build.lock"
    if [ -n "${DEW_RUST_ARTIFACTS:-}" ] && [ ! -f "$DEW_RUST_ARTIFACTS/$key/$extension" ]; then
      copied "$kept/$extension" "$DEW_RUST_ARTIFACTS/$key/$extension"
    fi
  fi
fi
copied "$kept/$extension" "$destination"
