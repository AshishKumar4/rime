#!/bin/sh
# Puts rust/'s Python extension (rime-py's cdylib, _rime.abi3.so) where this checkout imports it, from the root:
#   sh tools/build_rust.sh
# The build is keyed by what it is made of: rust/ as the checkout holds it (in git, its blobs and any change the
# working tree makes to them), rust-toolchain.toml's text, the flags cargo hands rustc from the environment, this
# machine's architecture and the abi3-py312 ABI, so a commit that leaves rust/ alone builds nothing. A key built is
# kept in the node's local mirror (DEW_RUST_KEPT, or ~/.cache/dew/rust-artifacts when unset): reads open a kept
# entry once and fall through to a build if evicted; writes publish atomically after the local checkout install.
# The pinned HiGHS source archive (`highs/highs-<commit>.tar.gz`) is likewise resolved (mirror pull or
# transient-retry HTTP fetch) and published to DEW_RUST_KEPT/highs strictly outside `.build.lock`, so
# Cargo only reads its verified node-local DEW_RUST_HOME/highs input.
# Where DEW_RUST_PREBUILT names an attempt-owned directory populated during connected gang preparation before
# entering an offline network namespace, it is checked first and populated on hit or build so mirror eviction
# before rank startup never forces an offline build.
# A build is this machine's only one at a time, in one source directory and one target directory kept across
# checkouts (DEW_RUST_HOME's), so cargo recompiles only the crates whose files changed. No checkout holds rust/:
# nothing to do.
#
# DEW_RUST_GLIBC, a glibc version: the extension links against that glibc's symbols alone, through zig's linker
# (cargo-zigbuild, which the caller puts on PATH with zig), so a wheel carrying it runs wherever that glibc or a
# later one does, not only where the machine that built it does (tools/ci/package.sh's wheel: 2.28).
set -eu
[ -d rust ] || exit 0
tools=$(cd "$(dirname "$0")" && pwd)
home=$(realpath -ms -- "${DEW_RUST_HOME:-$HOME/.cache/dew/rust}")
export DEW_RUST_HOME="$home"
target=$(realpath -ms -- "${CARGO_TARGET_DIR:-$home/target}")

crate_meta() {
  case "$1" in
    rime-py)
      library=_rime
      extension=$library.abi3.so
      ;;
    rime-xla)
      library=rime_xla
      extension=lib$library.so
      ;;
    rime-pjrt-cuda)
      library=rime_pjrt_cuda
      extension=lib$library.so
      ;;
    *)
      echo "build_rust.sh: unsupported DEW_RUST_CRATE=$1" >&2
      exit 1
      ;;
  esac
}

ext_digest=$(python3 "$tools/rust_inputs.py" extension-digest)
[ -n "$ext_digest" ] || { echo "build_rust.sh: failed to compute extension input digest" >&2; exit 1; }

crate_key() {
  {
    printf '%s\n' "$ext_digest"
    printf 'RUSTFLAGS=%s\nCARGO_ENCODED_RUSTFLAGS=%s\n' "${RUSTFLAGS:-}" "${CARGO_ENCODED_RUSTFLAGS:-}"
    uname -m
    echo abi3-py312
    echo "glibc=${DEW_RUST_GLIBC:-}"
    [ "$1" = rime-py ] || echo "crate=$1"
    [ -z "${CARGO_PROFILE_RELEASE_LTO:-}" ] || printf 'LTO=%s\n' "$CARGO_PROFILE_RELEASE_LTO"
    [ -z "${CARGO_INCREMENTAL:-}" ] || printf 'INC=%s\n' "$CARGO_INCREMENTAL"
    [ -z "${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-}" ] || printf 'CGU=%s\n' "$CARGO_PROFILE_RELEASE_CODEGEN_UNITS"
  } | sha256sum | cut -c1-32
}

kept_root=$(realpath -ms -- "${DEW_RUST_KEPT:-$HOME/.cache/dew/rust-artifacts}")
staged=$home/staged
crate=${DEW_RUST_CRATE:-rime-py}
crate_meta "$crate"
destination=${DEW_RUST_DESTINATION:-src}/$extension
key=$(crate_key "$crate")
kept=$kept_root/$key
prebuilt=${DEW_RUST_PREBUILT:+$(realpath -ms -- "$DEW_RUST_PREBUILT")/$key}
gen=$staged/$key.gen

if [ -z "${DEW_RUST_CRATES:-}" ]; then
  if [ -d "$destination" ] || { [ -n "$prebuilt" ] && [ -d "$prebuilt/$extension" ]; }; then
    echo "build_rust.sh: required destination is a directory" >&2
    exit 1
  fi
fi

ready_file() {  # path: regular non-empty file
  [ -f "$1" ] && [ -s "$1" ]
}

make_dir() {  # dir...: create directories, always naming the failing path on stderr
  for target_dir in "$@"; do
    if ! err=$(mkdir -p "$target_dir" 2>&1); then
      printf 'build_rust.sh: failed to create directory %s: %s\n' "$target_dir" "$err" >&2
      return 1
    fi
  done
}

copied_fd() {  # destination: copy stdin to exact-path destination atomically (0=ok, 1=empty src, 3=dest err)
  [ ! -d "$1" ] || { echo "build_rust.sh: destination is a directory: $1" >&2; return 3; }
  dir=$(dirname "$1")
  make_dir "$dir" || return 3
  part=$(mktemp "$dir/.$(basename "$1").XXXXXX") || return 3
  if ! cat > "$part"; then
    rm -f "$part"
    return 3
  fi
  if [ ! -s "$part" ]; then
    rm -f "$part"
    return 1
  fi
  if chmod 644 "$part" && mv -T "$part" "$1"; then
    return 0
  fi
  rm -f "$part"
  return 3
}

copied_open() {  # source destination [extra_destination]: pin `source` once (0=ok, 1=miss/empty, 2=dest err)
  [ ! -d "$1" ] || return 1
  rc=0
  (
    exec 3>&2
    exec 2>/dev/null
    exec 9< "$1"
    exec 2>&3 3>&-
    rc_fd=0
    copied_fd "$2" <&9 || rc_fd=$?
    [ "$rc_fd" -eq 0 ] || exit "$rc_fd"
    if [ "$#" -ge 3 ] && [ -n "$3" ]; then
      copied_fd "$3" < /proc/self/fd/9 || exit 3
    fi
  ) || rc=$?
  if [ "$rc" -eq 0 ]; then
    return 0
  fi
  if [ "$rc" -eq 3 ]; then
    return 2
  fi
  return 1
}

highs_pin_file="rust/crates/rime-highs/highs_pin.txt"
highs_resolver="rust/crates/rime-highs/highs_archive.py"

reap_mirror_tmp() {  # best-effort non-blocking sweep of dead extension `.part` files inside pinned `$kept_root/.tmp`
  if [ -f "$highs_resolver" ]; then
    python3 "$highs_resolver" reap-ext "$kept_root"
  fi
  return 0
}

publish_mirror() {  # source: best-effort pinned no-follow mirror publish for `_rime.abi3.so`
  if [ -f "$highs_resolver" ]; then
    python3 "$highs_resolver" publish-ext "$kept_root" "$key" "$extension" "$1"
  else
    echo "build_rust.sh: warning: missing $highs_resolver; skipping mirror publish for $kept/$extension" >&2
  fi
  return 0
}

stage_highs_from_mirror() {  # unlocked pre-build verification, local repair, mirror pull, and HTTP staging
  if [ -f "$highs_pin_file" ]; then
    if [ ! -f "$highs_resolver" ]; then
      echo "build_rust.sh: missing $highs_resolver" >&2
      exit 1
    fi
    python3 "$highs_resolver" stage "$highs_pin_file" "$home" "$kept_root" >/dev/null
  elif [ -f rust/crates/rime-highs/build.rs ]; then
    echo "build_rust.sh: missing $highs_pin_file" >&2
    exit 1
  fi
}

publish_highs_mirror() {  # unlocked post-build mirror publish/repair from verified `$home/highs`
  if [ -f "$highs_pin_file" ] && [ -f "$highs_resolver" ]; then
    python3 "$highs_resolver" publish "$highs_pin_file" "$home" "$kept_root"
  fi
  return 0
}

has_live_waiter() {  # key: returns 0 if any live waiter holds `.wait.<key>.*`
  for w in "$staged/.wait.$1".*; do
    [ -e "$w" ] || continue
    if flock -n "$w" true 2>/dev/null; then
      rm -f "$w"
    else
      return 0
    fi
  done
  return 1
}

reap_generation() {  # gen_dir key: removes `gen_dir` when both its owner and same-key waiters are gone
  [ -d "$1" ] || return 0
  if [ ! -e "$1/owner.lock" ] || flock -n "$1/owner.lock" true 2>/dev/null; then
    if ! has_live_waiter "$2"; then
      rm -rf "$1"
    fi
  fi
}

sweep_staged_locked() {  # caller holds `$home/.staged.lock`
  for w in "$staged"/.wait.*; do
    [ -e "$w" ] || continue
    if flock -n "$w" true 2>/dev/null; then
      rm -f "$w"
    fi
  done
  for d in "$staged"/.gen.*; do
    [ -d "$d" ] || continue
    if [ ! -e "$d/owner.lock" ] || flock -n "$d/owner.lock" true 2>/dev/null; then
      rm -rf "$d"
    fi
  done
  for g in "$staged"/*.gen; do
    [ -d "$g" ] || continue
    gkey=$(basename "$g" .gen)
    reap_generation "$g" "$gkey"
  done
}

reap_staged_nonblocking() {  # best-effort non-blocking sweep of abandoned staged generations on warm hits (row 17933)
  [ -d "$staged" ] || return 0
  (
    exec 5>"$home/.staged.lock" || exit 0
    flock -n 5 || exit 0
    sweep_staged_locked
  ) 2>/dev/null || true
}

sync_sources() {
  # The checkout's sources into the kept source directory, a file rewritten only where its bytes differ
  # (an unchanged file keeps its time there), so cargo's fingerprints see only what changed.
  sync_except=$(python3 "$tools/rust_inputs.py" sync-except)
  [ -n "$sync_except" ] || { echo "build_rust.sh: failed to resolve sync exclusions" >&2; exit 1; }
  set --
  for sub in $sync_except; do
    set -- "$@" --except "$sub"
  done
  python3 "$tools/sync_tree.py" rust "$home/src/rust" "$@"
  if [ -f rust-toolchain.toml ]; then
    if [ ! -f "$home/src/rust-toolchain.toml" ] || ! cmp -s rust-toolchain.toml "$home/src/rust-toolchain.toml"; then
      rm -f "$home/src/rust-toolchain.toml"
      cp rust-toolchain.toml "$home/src/rust-toolchain.toml"
    fi
  fi
  if [ -f licenses/highs-LICENSE ]; then
    make_dir "$home/src/licenses"
    if [ ! -f "$home/src/licenses/highs-LICENSE" ] || ! cmp -s licenses/highs-LICENSE "$home/src/licenses/highs-LICENSE"; then
      rm -f "$home/src/licenses/highs-LICENSE"
      cp licenses/highs-LICENSE "$home/src/licenses/highs-LICENSE"
    fi
  else
    rm -f "$home/src/licenses/highs-LICENSE"
  fi
  if [ -n "${DEW_RUST_SOURCE_TIMES:-}" ] && [ -f "$tools/ci/source_times.py" ]; then
    python3 "$tools/ci/source_times.py" restore "$DEW_RUST_SOURCE_TIMES" --root "$home/src"
  fi
}

run_cargo_build() {
  crates_to_build="$*"
  set -- -q --release --locked --manifest-path rust/Cargo.toml
  for c in $crates_to_build; do
    set -- "$@" -p "$c"
    if [ "$c" = rime-xla ]; then
      set -- "$@" --features rime-xla/highs
    fi
  done
  if [ -n "${DEW_RUST_GLIBC:-}" ]; then
    triple=$(uname -m)-unknown-linux-gnu
    set -- zigbuild "$@" --target "$triple.$DEW_RUST_GLIBC"
  else
    set -- build "$@"
  fi
  (cd "$home/src" && DEW_RUST_HOME=$home DEW_HIGHS_LOCAL_ONLY=1 CARGO_TARGET_DIR=$target sh "$tools/rust_toolchain.sh" cargo "$@")
}

if [ -n "${DEW_RUST_CRATES:-}" ]; then
  dest_dir=${DEW_RUST_DESTINATION:-src}
  missing=""
  for c in $DEW_RUST_CRATES; do
    crate_meta "$c"
    c_key=$(crate_key "$c")
    c_dest=$dest_dir/$extension
    c_kept=$kept_root/$c_key
    c_prebuilt=${DEW_RUST_PREBUILT:+$(realpath -ms -- "$DEW_RUST_PREBUILT")/$c_key}
    if [ -d "$c_dest" ] || { [ -n "$c_prebuilt" ] && [ -d "$c_prebuilt/$extension" ]; }; then
      echo "build_rust.sh: required destination is a directory" >&2
      exit 1
    fi
    if [ -n "$c_prebuilt" ]; then
      rc=0
      copied_open "$c_prebuilt/$extension" "$c_dest" || rc=$?
      if [ "$rc" -eq 0 ]; then
        continue
      fi
      [ "$rc" -eq 1 ] || exit "$rc"
    fi
    rc=0
    copied_open "$c_kept/$extension" "$c_dest" "${c_prebuilt:+$c_prebuilt/$extension}" || rc=$?
    if [ "$rc" -eq 0 ]; then
      continue
    fi
    [ "$rc" -eq 1 ] || exit "$rc"
    missing="$missing $c"
  done
  if [ -z "$missing" ]; then
    reap_mirror_tmp
    reap_staged_nonblocking
    exit 0
  fi
  make_dir "$home/src" "$staged"
  stage_highs_from_mirror
  exec 8>"$home/.build.lock"
  flock 8
  sync_sources
  if [ -n "${DEW_RUST_GLIBC:-}" ]; then
    built_dir=$target/$(uname -m)-unknown-linux-gnu/release
  else
    built_dir=$target/release
  fi
  # Separate `rime-xla` (`default = ["c-api"]`) from `rime-py`/`rime-pjrt-cuda` (`rime-xla` with
  # `default-features = false`) so Cargo feature unification never leaks `#[unsafe(no_mangle)]`
  # `rime-xla` C symbols into `_rime.abi3.so` or `librime_pjrt_cuda.so`.
  non_xla=""
  need_xla=0
  for c in $missing; do
    if [ "$c" = rime-xla ]; then
      need_xla=1
    else
      non_xla="$non_xla $c"
    fi
  done
  if [ -n "$non_xla" ]; then
    # shellcheck disable=SC2086
    run_cargo_build $non_xla
    for c in $non_xla; do
      crate_meta "$c"
      c_key=$(crate_key "$c")
      c_dest=$dest_dir/$extension
      c_prebuilt=${DEW_RUST_PREBUILT:+$(realpath -ms -- "$DEW_RUST_PREBUILT")/$c_key}
      copied_open "$built_dir/lib$library.so" "$c_dest" "${c_prebuilt:+$c_prebuilt/$extension}"
    done
  fi
  if [ "$need_xla" -eq 1 ]; then
    run_cargo_build rime-xla
    crate_meta rime-xla
    c_key=$(crate_key rime-xla)
    c_dest=$dest_dir/$extension
    c_prebuilt=${DEW_RUST_PREBUILT:+$(realpath -ms -- "$DEW_RUST_PREBUILT")/$c_key}
    copied_open "$built_dir/lib$library.so" "$c_dest" "${c_prebuilt:+$c_prebuilt/$extension}"
  fi
  exec 8>&-
  for c in $missing; do
    crate_meta "$c"
    key=$(crate_key "$c")
    kept=$kept_root/$key
    c_dest=$dest_dir/$extension
    if ! ready_file "$kept/$extension"; then
      publish_mirror "$c_dest"
    fi
  done
  reap_mirror_tmp
  publish_highs_mirror
  exit 0
fi

if [ -n "$prebuilt" ]; then
  rc=0
  copied_open "$prebuilt/$extension" "$destination" || rc=$?
  if [ "$rc" -eq 0 ]; then
    reap_staged_nonblocking
    exit 0
  fi
  [ "$rc" -eq 1 ] || exit "$rc"
fi
rc=0
copied_open "$kept/$extension" "$destination" "${prebuilt:+$prebuilt/$extension}" || rc=$?
if [ "$rc" -eq 0 ]; then
  reap_mirror_tmp
  reap_staged_nonblocking
  exit 0
fi
[ "$rc" -eq 1 ] || exit "$rc"

make_dir "$home/src" "$staged"
wait_file=""
gen_tmp=""
owned_gen=""
build_lock_open=0
meta_lock_open=0
fd7_open=0

cleanup() {
  rc=$?
  if [ "$fd7_open" -eq 1 ]; then
    exec 7>&- 2>/dev/null || true
    fd7_open=0
  fi
  if [ "$meta_lock_open" -eq 1 ]; then
    exec 5>&- 2>/dev/null || true
    meta_lock_open=0
  fi
  if [ "$build_lock_open" -eq 1 ]; then
    exec 8>&- 2>/dev/null || true
    build_lock_open=0
  fi
  # Serialize generation/waiter retirement on `.staged.lock` alone (never `.build.lock`), so a finished
  # build never waits behind another key's Cargo compilation on exit.
  if [ -n "$wait_file" ] || [ -n "$gen_tmp" ] || [ -n "$owned_gen" ]; then
    if exec 5>"$home/.staged.lock" 2>/dev/null && flock 5 2>/dev/null; then
      if [ -n "$wait_file" ]; then
        rm -f "$wait_file"
        exec 4>&- 2>/dev/null || true
        wait_file=""
      fi
      if [ -n "$gen_tmp" ]; then
        exec 6>&- 2>/dev/null || true
        rm -rf "$gen_tmp"
        gen_tmp=""
      fi
      if [ -n "$owned_gen" ]; then
        exec 6>&- 2>/dev/null || true
        reap_generation "$owned_gen" "$key"
        owned_gen=""
      else
        reap_generation "$gen" "$key"
      fi
      exec 5>&- 2>/dev/null || true
    else
      [ -n "$wait_file" ] && { rm -f "$wait_file"; exec 4>&- 2>/dev/null || true; }
      [ -n "$gen_tmp" ] && { exec 6>&- 2>/dev/null || true; rm -rf "$gen_tmp"; }
      [ -n "$owned_gen" ] && { exec 6>&- 2>/dev/null || true; }
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT

# Under `.staged.lock` alone (metadata-only, zero `.so` copies): reap dead temp/generation objects,
# pin any live same-key generation by opening a read FD to its immutable artifact, or register a
# live same-key waiter lease so a peer builder keeps the published generation alive until we pin it.
exec 5>"$home/.staged.lock"
meta_lock_open=1
flock 5

sweep_staged_locked

pinned=0
if ready_file "$gen/artifact"; then
  exec 7< "$gen/artifact"
  fd7_open=1
  pinned=1
else
  wait_file=$(mktemp "$staged/.wait.$key.XXXXXX")
  exec 4<>"$wait_file"
  flock -x 4
fi

exec 5>&-
meta_lock_open=0

checked_mirror=0
installed_from_mirror=0
while [ "$pinned" -eq 0 ]; do
  exec 8>"$home/.build.lock"
  build_lock_open=1
  flock 8

  # Re-check live generation (metadata-only under `.staged.lock`).
  exec 5>"$home/.staged.lock"
  meta_lock_open=1
  flock 5
  if ready_file "$gen/artifact"; then
    exec 7< "$gen/artifact"
    fd7_open=1
    pinned=1
    rm -f "$wait_file"
    exec 4>&-
    wait_file=""
    reap_generation "$gen" "$key"
  fi
  exec 5>&-
  meta_lock_open=0

  if [ "$pinned" -eq 1 ]; then
    exec 8>&-
    build_lock_open=0
    break
  fi

  # Never touch or stat the mirror path while holding `.build.lock`: drop `.build.lock` first for
  # one unlocked mirror lookup+copy while keeping `$wait_file` live (so any peer that builds and
  # publishes while we are descheduled keeps `$gen` available for our re-check above).
  if [ "$checked_mirror" -eq 0 ]; then
    checked_mirror=1
    exec 8>&-
    build_lock_open=0
    rc=0
    copied_open "$kept/$extension" "$destination" "${prebuilt:+$prebuilt/$extension}" || rc=$?
    if [ "$rc" -eq 0 ]; then
      reap_mirror_tmp
      installed_from_mirror=1
      pinned=1
      break
    fi
    [ "$rc" -eq 1 ] || exit "$rc"
    stage_highs_from_mirror
    continue
  fi

  sync_sources
  run_cargo_build "$crate"
  if [ -n "${DEW_RUST_GLIBC:-}" ]; then
    built=$target/$(uname -m)-unknown-linux-gnu/release/lib$library.so
  else
    built=$target/release/lib$library.so
  fi

  # Create and lock the private generation object under `.staged.lock` (metadata-only), stream
  # Cargo's mutable output outside `.staged.lock` while `.build.lock` still protects `$target`, then
  # publish the generation directory in one atomic rename under `.staged.lock`.
  exec 5>"$home/.staged.lock"
  meta_lock_open=1
  flock 5
  gen_tmp=$(mktemp -d "$staged/.gen.$key.XXXXXX")
  : > "$gen_tmp/owner.lock"
  exec 6<>"$gen_tmp/owner.lock"
  flock -x 6
  exec 5>&-
  meta_lock_open=0

  copied_open "$built" "$gen_tmp/artifact"

  exec 5>"$home/.staged.lock"
  meta_lock_open=1
  flock 5
  rm -rf "$gen"
  mv -T "$gen_tmp" "$gen"
  gen_tmp=""
  owned_gen=$gen
  exec 7< "$gen/artifact"
  fd7_open=1
  rm -f "$wait_file"
  exec 4>&-
  wait_file=""
  exec 5>&-
  meta_lock_open=0
  pinned=1

  exec 8>&-
  build_lock_open=0
done

if [ "$installed_from_mirror" -eq 0 ]; then
  copied_open /proc/self/fd/7 "$destination"
  if [ -n "$prebuilt" ]; then
    copied_open /proc/self/fd/7 "$prebuilt/$extension"
  fi
  if ! ready_file "$kept/$extension"; then
    publish_mirror /proc/self/fd/7
  else
    reap_mirror_tmp
  fi
  publish_highs_mirror
fi
