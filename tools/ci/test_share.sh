#!/usr/bin/env bash
# Cargo's runner for a CI cell that takes SHARE of a workspace's tests, "2/5" the second of five: each test binary
# runs every fifth of its own, from the second. A binary that cannot list its tests fails its cell.
set -euo pipefail
: "${SHARE:?}"
binary=$1
shift
listed=$("$binary" --list --format terse)
mapfile -t tests < <(awk -v share="$SHARE" '
  BEGIN { split(share, part, "/") } sub(/: test$/, "") && ++n % part[2] == part[1] % part[2]' <<< "$listed")
[ "${#tests[@]}" -eq 0 ] || exec "$binary" "$@" --exact "${tests[@]}"
