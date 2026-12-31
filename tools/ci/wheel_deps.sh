#!/usr/bin/env bash
# A tag-scoped Actions cache is invisible to the next tag. Use the immutable artifacts of
# releases and their candidates instead. Never import a PR build, an unrelated branch or a
# failed run. The runner, target, glibc, profile and Rust toolchain are in the artifact name.
set -euo pipefail
archive=$RUNNER_TEMP/wheel-deps.tar.zst
case "$1" in
  restore)
    if [ -z "${GH_TOKEN:-}" ]; then
      echo "Cold wheel build: no token to read a release's artifacts by"
      exit 0
    fi
    api=repos/$GITHUB_REPOSITORY/actions
    gh api --paginate "$api/artifacts?name=$DEPS&per_page=100" --jq '
      .artifacts[] | select(.expired == false) | .workflow_run
      | select(.head_repository_id == .repository_id) | [.id, .head_sha] | @tsv' > "$RUNNER_TEMP/wheel-runs"
    while read -r run sha; do
      git merge-base --is-ancestor "$sha" HEAD || continue
      source=$(gh api "$api/runs/$run" --jq '
        select((.path | IN(".github/workflows/release.yml", ".github/workflows/ci.yml")) and .conclusion == "success"
               and (.event == "push" or .event == "workflow_dispatch")) | .head_sha')
      if [[ $source == "$sha" ]]; then
        echo "Restoring $DEPS from release run $run at $sha"
        gh run download "$run" --name "$DEPS" --dir "$RUNNER_TEMP"
        mkdir -p "$HOME/.cache"
        tar --zstd -xf "$archive" -C "$HOME/.cache"
        exit 0
      fi
    done < "$RUNNER_TEMP/wheel-runs"
    echo "Cold wheel build: no successful release ancestor with $DEPS"
    ;;
  save)
    # Workspace packages inherit the release version, so Cargo rebuilds them on each
    # version bump. Keep their dependencies and the independently keyed HiGHS build.
    # Cargo owns the paths of all outputs (including build scripts and static archives).
    manifest=$DEW_RUST_HOME/src/rust/Cargo.toml
    cargo=(sh tools/rust_toolchain.sh cargo)
    "${cargo[@]}" metadata --locked --offline --format-version 1 --no-deps --manifest-path "$manifest" \
      | jq -r '.packages[].name' > "$RUNNER_TEMP/wheel-workspace"
    packages=()
    while read -r name; do packages+=(-p "$name"); done < "$RUNNER_TEMP/wheel-workspace"
    "${cargo[@]}" clean --manifest-path "$manifest" --release --target "$(uname -m)-unknown-linux-gnu" "${packages[@]}"
    tar --format=posix -I 'zstd -T0' -cf "$archive" -C "$HOME/.cache" \
      dew/rust/target dew/rust/highs dew/rust/cargo/registry dew/rust/cargo/git zig
    ;;
esac
