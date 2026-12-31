#!/usr/bin/env bash
# What CI checks with Miri, of the crates named or of all four: rime-ffi's tests, rime-xla's C ABI (its only unsafe module),
# rime-fs's (which open files), and rime-pjrt's C API. Pure-safe (#![forbid(unsafe_code)]) modules run natively
# under `cargo test` instead of spending >25 min interpreting CM02 ranking in Miri.
#
# When DEW_MIRI_PASSED names a cache directory, crates whose sound `crate-digest` already passed are
# skipped; remaining crates compile once (`--no-run`) and run concurrently across isolated target copies.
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
    touch "$passed/$crate-$dig"  # Used, and so kept (tools/ci/kept.py).
    echo "$crate: Miri passed on this build already ($dig)"
    return 0
  fi
  need+=("$crate")
}

[ $# -gt 0 ] || set -- rime-ffi rime-xla rime-fs rime-pjrt
for crate in "$@"; do
  case $crate in
    # Its build script reads the manifest, build script, sources and data of every crate.
    rime-pjrt) check_crate rime-pjrt rust/crates/rime-pjrt/tests/fixtures rust/crates/*/{Cargo.toml,build.rs,src,data} ;;
    *) check_crate "$crate" ;;
  esac
done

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

pids=()
crates=()
log_files=()

# Runs the command $2... for crate $1 beside the others, in a target of its own.
spawn() {
  local crate=$1 log=$work_dir/log-${#pids[@]}.txt tdir=$work_dir/target-${#pids[@]}
  shift
  cp -a "$base_target" "$tdir"
  (
    start=$(date +%s)
    CARGO_TARGET_DIR="$tdir" "$@"
    echo "[$crate] OK in $(( $(date +%s) - start ))s"
  ) >"$log" 2>&1 &
  pids+=("$!")
  crates+=("$crate")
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

# Those tests under Miri, in $3 processes. Not one a test: each process interprets again the facts it reads.
check() {
  local crate=$1 names tests own share at
  names=$(CARGO_TARGET_DIR="$base_target" tests_of "$crate" "$2")
  mapfile -t tests <<< "$names"
  for ((share = 0; share < $3 && share < ${#tests[@]}; share++)); do
    own=()
    for ((at = share; at < ${#tests[@]}; at += $3)); do own+=("${tests[$at]}"); done
    spawn "$crate" sh tools/miri.sh test --manifest-path rust/Cargo.toml -p "$crate" --lib --locked -- --exact "${own[@]}"
  done
}

# As many processes as cores: rime-xla's four tests each have one, as the longest takes all of a job's minutes but two.
cores=$(nproc)
for crate in "${need[@]}"; do
  case $crate in
    rime-xla) check rime-xla c_api:: "$cores" ;;
    rime-pjrt) check rime-pjrt abi:: "$cores" ;;
    # rime-fs's tests open files.
    rime-fs) MIRIFLAGS=-Zmiri-disable-isolation check rime-fs "" 1 ;;
    rime-ffi) check rime-ffi "" 1 ;;
    *) echo "miri_checks.sh: no checks of $crate" >&2; exit 2 ;;
  esac
done

declare -A red=()
for i in "${!pids[@]}"; do
  rc=0
  wait "${pids[$i]}" || rc=$?
  echo "=== Miri: ${crates[$i]} (exit $rc) ==="
  cat "${log_files[$i]}"
  [ "$rc" -eq 0 ] || red[${crates[$i]}]=1
done
for crate in "${need[@]}"; do
  if [ -n "$passed" ] && [ -z "${red[$crate]:-}" ]; then touch "$passed/$crate-${digest_of[$crate]}"; fi
done
[ "${#red[@]}" -eq 0 ]
