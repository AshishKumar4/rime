#!/usr/bin/env bash
# What CI checks with Miri: rime-ffi's tests, rime-xla's C ABI (its only unsafe module), rime-fs's
# (which open files), and rime-pjrt's C API. Pure-safe (#![forbid(unsafe_code)]) modules run natively
# under `cargo test` instead of spending >25 min interpreting CM02 ranking in Miri.
#
# When DEW_MIRI_PASSED names a cache directory, crates whose sound `crate-digest` already passed are
# skipped; remaining crates compile once (`--no-run`) and run concurrently across isolated target
# copies so multi-core runners finish cold Miri checks in ~3 minutes instead of ~10.
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
set -euo pipefail

passed="${DEW_MIRI_PASSED:-}"
if [ -n "$passed" ]; then
  mkdir -p "$passed"
fi

declare -A digest_of
need=()

check_crate() {
  local crate="$1"
  shift
  local dig
  dig=$(python3 tools/rust_inputs.py crate-digest "$crate" tools/miri.sh tools/miri_checks.sh tools/ci/test_bundle.py "$@")
  digest_of["$crate"]="$dig"
  if [ -n "$passed" ] && [ -e "$passed/$crate-$dig" ]; then
    echo "$crate: Miri passed on this build already ($dig)"
    return 0
  fi
  need+=("$crate")
}

check_crate rime-ffi
check_crate rime-xla
check_crate rime-fs
# rime-pjrt's build script reads the manifest, build script, sources and data of every crate.
check_crate rime-pjrt rust/crates/rime-pjrt/tests/fixtures rust/crates/*/{Cargo.toml,build.rs,src,data}

if [ "${#need[@]}" -eq 0 ]; then
  echo "All Miri crates passed on this build already."
  exit 0
fi

# Compile all needed crate test targets once into a shared base target directory (also installs
# Miri's nightly + sysroot under flock), then fan out execution across isolated target copies so
# parallel Miri processes never contend on Cargo's target lock.
scratch_root="${RUNNER_TEMP:-${DEW_RUST_HOME:-$HOME/.cache/dew/rust}}"
mkdir -p "$scratch_root"
work_dir=$(mktemp -d "$scratch_root/miri-work.XXXXXX")
trap 'rm -rf "$work_dir"' EXIT

base_target="${CARGO_TARGET_DIR:-$work_dir/base-target}"
mkdir -p "$base_target"

build_args=()
for crate in "${need[@]}"; do
  build_args+=(-p "$crate")
done

t0=$(date +%s)
CARGO_TARGET_DIR="$base_target" sh tools/miri.sh test \
  --manifest-path rust/Cargo.toml "${build_args[@]}" --lib --locked --no-run
echo "Miri compile (${need[*]}) finished in $(( $(date +%s) - t0 ))s"

has_crate() {
  local want="$1"
  for c in "${need[@]}"; do
    [ "$c" = "$want" ] && return 0
  done
  return 1
}

mark_passed() {
  local crate="$1"
  if [ -n "$passed" ]; then
    touch "$passed/$crate-${digest_of[$crate]}"
  fi
}

pids=()
labels=()
log_files=()

spawn_worker() {
  local label="$1"
  shift
  local tdir="$work_dir/target-$label"
  local log="$work_dir/log-$label.txt"
  cp -a "$base_target" "$tdir"
  (
    start=$(date +%s)
    CARGO_TARGET_DIR="$tdir" "$@"
    echo "[$label] OK in $(( $(date +%s) - start ))s"
  ) >"$log" 2>&1 &
  pids+=("$!")
  labels+=("$label")
  log_files+=("$log")
}

# The library tests of crate $1 whose names $2 is in, one a line. There has to be one: libtest passes a filter that names
# none.
tests_of() {
  local listed
  listed=$(sh tools/miri.sh test --manifest-path rust/Cargo.toml -p "$1" --lib --locked -- ${2:+"$2"} --list --format terse) || return
  python3 -c '
import sys
from tools.ci.test_bundle import parse_test_list
tests = parse_test_list(sys.argv[3])
if not tests:
    raise SystemExit(f"{sys.argv[1]} has no test named {sys.argv[2]!r}")
print("\n".join(tests))' "$1" "$2" "$listed"
}

# Those tests under Miri.
run_suite() {
  tests_of "$1" "$2" > /dev/null
  sh tools/miri.sh test --manifest-path rust/Cargo.toml -p "$1" --lib --locked -- ${2:+"$2"}
}

# rime-fs's tests open files.
run_fs() {
  export MIRIFLAGS="-Zmiri-disable-isolation"
  run_suite rime-fs ""
}

xla_halves=0
if has_crate rime-xla; then
  xla_names=$(CARGO_TARGET_DIR="$base_target" tests_of rime-xla c_api::)
  mapfile -t xla_tests <<< "$xla_names"
  if [ "${#xla_tests[@]}" -ge 2 ]; then
    even=()
    odd=()
    for idx in "${!xla_tests[@]}"; do
      if (( idx % 2 == 0 )); then
        even+=("${xla_tests[$idx]}")
      else
        odd+=("${xla_tests[$idx]}")
      fi
    done
    xla_halves=2
    spawn_worker rime-xla-0 sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-xla --lib --locked -- --exact "${even[@]}"
    spawn_worker rime-xla-1 sh tools/miri.sh test --manifest-path rust/Cargo.toml -p rime-xla --lib --locked -- --exact "${odd[@]}"
  else
    xla_halves=1
    spawn_worker rime-xla-0 run_suite rime-xla c_api::
  fi
fi

if has_crate rime-pjrt; then
  spawn_worker rime-pjrt run_suite rime-pjrt abi::
fi

if has_crate rime-ffi; then
  spawn_worker rime-ffi run_suite rime-ffi ""
fi

if has_crate rime-fs; then
  spawn_worker rime-fs run_fs
fi

declare -A status_of
failed=0
for i in "${!pids[@]}"; do
  rc=0
  wait "${pids[$i]}" || rc=$?
  lbl="${labels[$i]}"
  status_of["$lbl"]="$rc"
  echo "=== Miri: $lbl (exit $rc) ==="
  cat "${log_files[$i]}"
  if [ "$rc" -ne 0 ]; then
    failed=1
  fi
done

for crate in rime-ffi rime-fs rime-pjrt; do
  if has_crate "$crate" && [ "${status_of[$crate]:-1}" -eq 0 ]; then
    mark_passed "$crate"
  fi
done
if has_crate rime-xla; then
  xla_ok=1
  for (( h=0; h<xla_halves; h++ )); do
    if [ "${status_of[rime-xla-$h]:-1}" -ne 0 ]; then
      xla_ok=0
    fi
  done
  if [ "$xla_ok" -eq 1 ]; then
    mark_passed rime-xla
  fi
fi

exit "$failed"
