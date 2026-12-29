#!/usr/bin/env bash
# lean_toolchain.sh restore|save NAME: Lean and the part of Mathlib its proofs reach (tools/aeneas_lean.sh), 2 GB, as an
# artifact NAME of a run of main, which any branch may read. As a cache it was the one read longest ago whenever a few
# merges in a row left Lean alone, and the first put out of the repository's 10 GB: the next to touch a proof installed it
# again, for ten minutes (2026-12-29). Artifacts are not of those. `restore` says `hit=true` where it found one.
set -euo pipefail
name=$2 archive=$RUNNER_TEMP/lean-toolchain.tar.zst home=$HOME/.cache/dew/verify
case "$1" in
  restore)
    # Main's alone, as its own caches are: what a branch installed is that branch's to vouch for.
    run=$(gh api "repos/$GITHUB_REPOSITORY/actions/artifacts?name=$name&per_page=100" --jq '
      [.artifacts[] | select(.expired == false) | .workflow_run
       | select(.head_branch == "main" and .head_repository_id == .repository_id) | .id][0] // empty')
    if [ -z "$run" ]; then
      echo "No run of main keeps $name"
      exit 0
    fi
    gh run download "$run" --repo "$GITHUB_REPOSITORY" --name "$name" --dir "$RUNNER_TEMP"
    mkdir -p "$home"
    tar -I zstd -xf "$archive" -C "$home"
    rm "$archive"
    echo "hit=true" >> "$GITHUB_OUTPUT"
    ;;
  save)
    tar -I 'zstd -T0' -cf "$archive" -C "$home" elan lake-packages
    ;;
esac
