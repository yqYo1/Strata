#!/usr/bin/env bash
# Sourced by the standalone and embedded Qwen4 builders.
# Keep both entrypoints on the same ordered source set.
qwen4_patches=(
    tools/sycl/patches/01-zen3-avx2-experts.patch
    tools/sycl/patches/02-qwen4-decode-vram-usm.patch
    tools/sycl/patches/03-qwen4-layer-major-prefill.patch
    tools/sycl/patches/04-qwen4-nvfp4-kv-1m.patch
    tools/sycl/patches/05-sycl-stager-hang-fix.patch
    tools/sycl/patches/06-qwen4-prefill-ids.patch
    tools/sycl/patches/07-qwen4-openai-count.patch
    tools/sycl/patches/08-qwen4-prefill-launch.patch
    tools/sycl/patches/09-qwen4-output-budgets.patch
)

# Compare the applied tree to an independent replay before recording it.
qwen4_source_digest() (
    set -euo pipefail
    local src=$1 revision=$2 repo=$3
    shift 3
    local actual expected private_index p untracked
    [[ $# -gt 0 && $(git -C "$src" rev-parse HEAD) == "$revision" ]] ||
        { echo 'Wrong Qwen4 source or empty patch set' >&2; exit 1; }
    git -C "$repo" diff --quiet HEAD -- tools/sycl/patches || exit 1
    for p in "$@"; do
        [[ -f $repo/$p && ! -L $repo/$p &&
           $(git -C "$repo" hash-object "$repo/$p") == "$(git -C "$repo" rev-parse "HEAD:$p")" ]] ||
            { echo "Uncommitted Qwen4 patch $p" >&2; exit 1; }
    done
    untracked=$(git -C "$src" ls-files --others) || exit 1
    [[ -z $untracked ]] ||
        { echo 'Untracked Qwen4 source files' >&2; exit 1; }
    git -C "$src" diff --quiet --no-ext-diff -- || exit 1
    actual=$(git -C "$src" diff --cached --no-ext-diff --binary "$revision" | sha256sum) || exit 1
    private_index=$(mktemp -d) || exit 1
    trap 'rm -f -- "$private_index/index" "$private_index/index.lock"; rmdir -- "$private_index"' EXIT
    export GIT_INDEX_FILE=$private_index/index
    git -C "$src" read-tree "$revision" || exit 1
    for p in "$@"; do
        git -C "$src" apply --cached "$repo/$p" || exit 1
    done
    expected=$(git -C "$src" diff --cached --no-ext-diff --binary "$revision" | sha256sum) || exit 1
    [[ $expected == "$actual" ]] ||
        { echo 'Qwen4 source differs from committed patch replay' >&2; exit 1; }
    printf '%s\n' "${expected%% *}"
)
