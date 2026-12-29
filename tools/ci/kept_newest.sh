#!/usr/bin/env bash
# kept_newest.sh PREFIX...: of each cache rolled forward, a key a commit or a run, each branch's newest entry kept and the
# older ones let go, which no run reads again. Each push of main left another copy (1.4 GB a runtime target, 0.8 a Rust
# target) and each run of a branch its GPUs' launches, and the copies put main's toolchains out of the repository's 10 GB.
set -euo pipefail
for prefix in "$@"; do
  gh api --paginate "repos/$GITHUB_REPOSITORY/actions/caches?key=$prefix&per_page=100" --jq '.actions_caches[]' |
    jq -rs 'group_by(.ref)[] | sort_by(.created_at)[:-1][] | .id' |
    while read -r id; do
      gh api -X DELETE "repos/$GITHUB_REPOSITORY/actions/caches/$id" > /dev/null
    done
done
