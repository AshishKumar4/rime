#!/usr/bin/env bash
# kept_newest.sh PREFIX...: of each cache main rolls forward, a key a commit or a run, the newest entry on main kept and
# the older ones let go. Each push left another copy (1.4 GB a runtime target, 0.8 a Rust target), and the copies put
# the 4 GB of Lean's toolchains out of the repository's 10 GB, so every Lean run installed them again.
set -euo pipefail
for prefix in "$@"; do
  gh api "repos/$GITHUB_REPOSITORY/actions/caches?ref=refs/heads/main&key=$prefix&sort=created_at&direction=desc&per_page=100" \
    --jq '.actions_caches[1:][] | .id' |
    while read -r id; do
      gh api -X DELETE "repos/$GITHUB_REPOSITORY/actions/caches/$id" > /dev/null
    done
done
