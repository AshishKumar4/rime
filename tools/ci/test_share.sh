#!/usr/bin/env bash
# Cargo's runner for a CI cell that takes SHARE of a workspace's tests, "2/5" the second of five: each test binary
# runs every fifth of its own, from the second.
set -euo pipefail
binary=$1
shift
mapfile -t tests < <("$binary" --list --format terse | sed -n 's/: test$//p' | awk -v share="$SHARE" '
  BEGIN { split(share, part, "/") } NR % part[2] == part[1] % part[2]')
[ "${#tests[@]}" -eq 0 ] || exec "$binary" "$@" --exact "${tests[@]}"
