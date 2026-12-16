#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
set -euo pipefail
umask 077
entry=$(realpath -- "${BASH_SOURCE[0]}")
repo=$(git -C "$(dirname -- "$entry")" rev-parse --show-toplevel)
upstream=$(ghq list -p --exact github.com/Niko1221/Strata)
assets=$HOME/.local/share/strata-sycl/models/qwen4-35b-a3b
py=$HOME/.local/share/strata-sycl/venv/bin/python3
oneapi=/opt/intel/oneapi/2026.2/oneapi-vars.sh
compiler=/opt/intel/oneapi/compiler/2026.2
adapter=$compiler/lib/libur_adapter_level_zero_v2.so.0
lock=$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock
cmake=/usr/bin/cmake
ninja=/usr/bin/ninja
fail() { echo "Qwen4 Arc: $*" >&2; exit 1; }
match() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status || fail "hash mismatch: $2"; }
check_repo_file() {
    local p=$1
    [[ $(git -C "$repo" hash-object "$repo/$p") == "$(git -C "$repo" rev-parse "HEAD:$p")" ]] || fail "commit $p first"
}
usage() { echo "Usage: $0 [--engine {0178-opt,v0229,0178}] build | {prepare|serve} [--model {unsloth,unbound}] [--mtp | --dflash2 [--draft-selector {q4,bf16}] [--draft-conf P]] [--slot-save-path DIR] [--engram {ssd,ram}] [--context N] [--fast-prefill | --prefill-chunk N] [--profile {uniform,calibrated}] [--kv {int8,k8v4,q4_0,fp16,nvfp4}] [--kv-resident N] [--layer-major | --no-layer-major] [--spec N] [--spec-min-p P] [--suffix-draft {0,1}] [--mtp-q4 {off,proj,head,all}] [--mtp-hnorm {pooled,stream}] [--expert-cache N] [--vram-reserve-mib N]" >&2; exit 2; }
engine=0178-opt
if [[ $# -ge 2 && $1 == --engine ]]; then
    engine=$2
    shift 2
fi
case $engine in
    v0229)
        rev=3f72fa282604d2405e00a73c928c5076bc0c0df0
        src=$upstream/.worktree/qwen4-arc-v0229
        state=$HOME/.local/state/strata-sycl/qwen4-arc-v0229
        patch=tools/sycl/qwen4_arc_upstream.patch
        ;;
    0178)
        rev=3c18849d1ec6a9d737c05a691b0f339f502da6e5
        src=$upstream/.worktree/qwen4-arc-0178
        state=$HOME/.local/state/strata-sycl/qwen4-arc-0178
        patch=""
        ;;
    0178-opt)
        rev=3c18849d1ec6a9d737c05a691b0f339f502da6e5
        src=$upstream/.worktree/qwen4-arc-0178-opt-panel
        state=$HOME/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
        patch=""
        ;;
    *) usage ;;
esac
build=$state/build
check_repo_file tools/sycl/qwen4_arc.sh
patches=()
fixture=bench/sycl/q4_dflash2/parity.cpp
score=bench/sycl/q4_dflash2/score.inc
decode_head=bench/sycl/q4_dflash2/head.inc
expert=bench/sycl/q4_dflash2/expert.inc
gdn=bench/sycl/q4_dflash2/gdn.inc
allocation=bench/sycl/q4_prefill_admission.hpp
observer=bench/sycl/q4_dflash2/observe.inc
renderer=tools/sycl/qwen4_tail_probe.py
if [[ $engine == 0178-opt ]]; then
    check_repo_file "$fixture"
    check_repo_file "$score"
    check_repo_file "$decode_head"
    check_repo_file "$expert"
    check_repo_file "$gdn"
    check_repo_file "$allocation"
    check_repo_file "$observer"
    check_repo_file "$renderer"
    check_repo_file tools/sycl/qwen4_dflash2_check.py
    check_repo_file tools/sycl/qwen4_dflash2.py
    shopt -s nullglob
    _patch_paths=("$repo"/tools/sycl/patches/[0-9][0-9]-*.patch)
    shopt -u nullglob
    (( ${#_patch_paths[@]} > 0 )) || fail 'no patches found under tools/sycl/patches/[0-9][0-9]-*.patch'
    while IFS= read -r p; do
        patches+=("${p#"$repo/"}")
    done < <(LC_ALL=C printf '%s\n' "${_patch_paths[@]}" | LC_ALL=C sort)
elif [[ -n $patch ]]; then
    patches=("$patch")
fi
for p in "${patches[@]}"; do
    check_repo_file "$p"
done
patch_manifest() {
    (cd "$repo" && sha256sum "${patches[@]}")
}
expected_combined_diff_hash() (
    # Reconstruct the patch chain in a private index without touching any
    # working files or turning an arbitrary local diff into a receipt.
    local tmp p
    tmp=$(mktemp -d) || exit 1
    trap 'rm -f -- "$tmp/index" "$tmp/index.lock"; rmdir -- "$tmp"' EXIT
    export GIT_INDEX_FILE="$tmp/index"
    git -C "$src" read-tree "$rev" || exit 1
    for p in "${patches[@]}"; do
        git -C "$src" apply --cached "$repo/$p" || fail "cannot resolve: $p"
    done
    git -C "$src" diff --cached --no-ext-diff --binary "$rev" | sha256sum | awk '{print $1}'
)
check_source() {
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || fail 'wrong upstream source revision'
    [[ -z $(git -C "$src" ls-files --others) ]] || fail 'unexpected files in upstream source directory'
    if [[ $engine == 0178-opt ]]; then
        ! git -C "$src" diff --quiet HEAD || fail 'patches are not applied in 0178-opt upstream source directory'
        local actual
        actual=$(git -C "$src" diff --no-ext-diff --binary HEAD | sha256sum | awk '{print $1}')
        if [[ -f $state/patches.sha256 && -f $state/src-diff.sha256 ]]; then
            patch_manifest | cmp -s "$state/patches.sha256" - || fail 'committed patches changed; rebuild 0178-opt'
            [[ $actual == "$(cat "$state/src-diff.sha256")" ]] || fail 'upstream source does not match the committed patches'
        else
            local expected
            expected=$(expected_combined_diff_hash) || fail 'patch replay failed'
            [[ $actual == "$expected" ]] || fail 'upstream source does not match the committed patches'
        fi
    elif [[ -n $patch ]]; then
        git -C "$src" diff --no-ext-diff --binary -U0 HEAD | cmp -s "$repo/$patch" - || fail 'upstream source does not match the committed patch'
    else
        git -C "$src" diff --quiet HEAD || fail 'unmodified upstream source directory has local changes'
    fi
}
build_inputs() {
    if [[ $engine == 0178-opt ]]; then
        sha256sum "$repo/$fixture" "$repo/$score" "$repo/$decode_head" "$repo/$expert" "$repo/$gdn" "$repo/$allocation" "$repo/$observer" "$repo/$renderer" "$state/q4_context_gate.cpp"
        # Pin both the offline compiler and Level Zero dependencies.
        check_repo_file tools/sycl/qwen4_arc_gpu.sha256
        match 5e12b569a2d875c8fc9d9dee262b7a7c49abb4f6a2662ca8e89b8445cc5fe945 /usr/bin/ocloc
        sha256sum --check --status "$repo/tools/sycl/qwen4_arc_gpu.sha256" || fail 'GPU toolchain changed'
        cat "$repo/tools/sycl/qwen4_arc_gpu.sha256"
    fi
    sha256sum "$oneapi" "$compiler/bin/icx" "$compiler/bin/icpx" "$compiler/bin/compiler/clang-23" \
        "$cmake" "$ninja" /usr/bin/ocloc "$adapter" "$compiler/lib/libsycl.so" \
        "$compiler/lib/libur_loader.so" /opt/intel/oneapi/mkl/2026.2/lib/libmkl_sycl_blas.so
}
load_oneapi() {
    export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
    unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH CMAKE_PREFIX_PATH PYTHONPATH
    set +u
    # shellcheck disable=SC1090
    source "$oneapi" --force >/dev/null
    set -u
    export PYTHONDONTWRITEBYTECODE=1
    export ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_ADAPTERS_FORCE_LOAD="$adapter"
    export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0
    export STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0
    export SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0
    export UR_LOG_LEVEL_ZERO='level:warning;flush:warning;output:stderr'
}
check_build() {
    [[ -f $state/build-inputs.sha256 && -f $state/build-source && -f $state/strata.sha256 ]] || fail 'run build first'
    [[ $(cat "$state/build-source") == "$rev" ]] || fail 'build is from another source revision'
    sha256sum --check --status "$state/build-inputs.sha256" || fail 'build inputs have changed'
    sha256sum --check --status "$state/strata.sha256" || fail 'native executable has changed'
    if [[ $engine == 0178-opt ]]; then
        [[ -f $state/patches.sha256 && -f $state/src-diff.sha256 ]] || fail 'missing patch manifest; rebuild 0178-opt'
        patch_manifest | cmp -s "$state/patches.sha256" - || fail 'committed patches changed; rebuild 0178-opt'
    fi
    local recorded current
    recorded=$(cat "$state/build-recipe")
    current=$(git -C "$repo" hash-object "$entry")
    # For v0229, 0178, and 0178-opt, these exact prior launcher hashes use the same native
    # build arm, source revision/patches, and tool/runtime inputs; only default CLI flags changed.
    if [[ $engine == v0229 ]]; then
        [[ $recorded == "$current" || $recorded == 40307c7b23fc197c7b6141fba28f756d3756a2f4 ]] || fail 'build recipe has changed'
    elif [[ $engine == 0178 ]]; then
        [[ $recorded == "$current" || $recorded == 5485684538cb392780409229e46ebbded6a21929 ]] || fail 'build recipe has changed'
    else
        [[ $recorded == "$current" ]] || fail 'build recipe has changed'
    fi
}
[[ $# -ge 1 ]] || usage
action=$1
shift
mkdir -p -- "$state"
exec 9>"$lock"
flock -n 9 || fail 'another Strata measurement or server owns the lock'
case $action in
    build)
        [[ $# == 0 ]] || usage
        [[ ! -e $state/strata.sha256 ]] || { check_source; check_build; exit 0; }
        if [[ $engine == 0178-opt ]]; then
            git -C "$repo" diff --quiet HEAD -- bench/sycl/q4_dflash2 tools/sycl || fail 'commit trial inputs first'
            [[ -z $(git -C "$repo" ls-files --others --exclude-standard -- bench/sycl/q4_dflash2 tools/sycl) ]] ||
                fail 'untracked controller or patch'
        fi
        git -C "$upstream" cat-file -e "$rev:engine/sycl/CMakeLists.txt" || fail "fetch upstream $rev first"
        if [[ ! -d $src ]]; then git -C "$upstream" worktree add --detach "$src" "$rev"; fi
        if [[ $engine == 0178-opt ]]; then
            if git -C "$src" diff --quiet HEAD && [[ -z $(git -C "$src" ls-files --others) ]]; then
                for p in "${patches[@]}"; do
                    git -C "$src" apply --index "$repo/$p" || fail "patch failed to apply: $p"
                done
            fi
            [[ ! -e $state/patches.sha256 && ! -e $state/src-diff.sha256 ]] || fail 'incomplete build already present'
            check_source
            patch_manifest > "$state/patches.sha256"
            git -C "$src" diff --no-ext-diff --binary HEAD | sha256sum | awk '{print $1}' > "$state/src-diff.sha256"
            git -C "$repo" rev-parse HEAD > "$state/build-revision"
            "$py" -B "$repo/$renderer" generate
        elif [[ -n $patch ]] && git -C "$src" diff --quiet HEAD; then
            git -C "$src" apply --unidiff-zero "$repo/$patch"
        fi
        check_source
        build_inputs > "$state/build-inputs.sha256"
        if [[ $engine == 0178-opt ]]; then
            [[ $(tail -n +10 "$state/build-inputs.sha256" | sha256sum | cut -d' ' -f1) == \
               1c7f8dd425d63e8f6a4c3af654ca64b53e7a43036bd566175454e50c4cf08193 ]] || fail 'different Arc toolchain'
        fi
        load_oneapi
        cmake_extra=()
        targets=(strata)
        if [[ $engine == 0178-opt ]]; then
            cmake_extra+=("-DSTRATA_Q4_TAIL_SOURCE=$state/q4_context_gate.cpp"
                          -DSTRATA_CPU_ARCH=znver3 "-DSTRATA_Q4_DF2_FIXTURE=$repo/$fixture"
                          -DCMAKE_EXE_LINKER_FLAGS=-fsycl-max-parallel-link-jobs=5
                          -DCMAKE_JOB_POOLS=sycl_link=1 -DCMAKE_JOB_POOL_LINK=sycl_link)
            targets+=(q4_dflash2_parity q4_context_gate)
        fi
        timeout -k 10s 180s "$cmake" -S "$src/engine/sycl" -B "$build" -G Ninja \
            -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER="$compiler/bin/icx" -DCMAKE_CXX_COMPILER="$compiler/bin/icpx" \
            -DSTRATA_GEOMETRY=q4_lite -DSTRATA_SYCL_AOT=bmg-g21 \
            "${cmake_extra[@]}" \
            -DSTRATA_SYCL_PARITY=OFF -DSTRATA_SYCL_IQ_DECODE_FAST=ON
        timeout -k 20s 3600s "$cmake" --build "$build" --target "${targets[@]}" --parallel 6
        check_source
        sha256sum --check --status "$state/build-inputs.sha256" || fail 'build inputs changed'
        printf '%s\n' "$rev" > "$state/build-source"
        git -C "$repo" hash-object "$entry" > "$state/build-recipe"
        if [[ $engine == 0178-opt ]]; then
            sha256sum "$build/q4_dflash2_parity" "$build/q4_context_gate" > "$state/parity.sha256"
        fi
        sha256sum "$build/strata" > "$state/strata.sha256"
        ;;
    check-draft)
        [[ $engine == 0178-opt && $# == 1 ]] || usage
        check_repo_file tools/sycl/qwen4_dflash2.py
        check_repo_file tools/sycl/qwen4_dflash2_check.py
        check_source
        check_build
        sha256sum --check --status "$state/parity.sha256" || fail 'DFlash2 parity executable changed'
        load_oneapi
        export STRATA_COPY_ENGINE=0 STRATA_ESIMD_LV=2 STRATA_DF2_RING_LOG=1 STRATA_PREFILL_MMQ=0
        export UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
        export UR_LOG_VALIDATION='level:warning;flush:warning;output:stderr'
        if [[ $1 == mask || $1 == score-trace || $1 == head-trace || $1 == expert-trace || $1 == gdn-trace || ${STRATA_Q4_PANEL_FIXTURE:-} == trace ]]; then
            export UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
            export UR_LOG_TRACING='level:info;flush:info;output:stderr'
        fi
        exec "$py" -B "$repo/tools/sycl/qwen4_dflash2_check.py" "$state" "$assets" "$1" "$src/terminal"
        ;;
    prepare|serve)
        check_repo_file tools/sycl/qwen4_arc.py
        check_repo_file tools/sycl/qwen4_dflash2.py
        check_repo_file tools/sycl/qwen4_unbound_trunk.py
        check_source
        check_build
        load_oneapi
        if [[ $action == serve ]]; then
            render=/dev/dri/by-path/pci-0000:05:00.0-render
            [[ -r $render && -w $render ]] || fail 'Arc render device is not accessible'
            export UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
            export UR_LOG_VALIDATION='level:warning;flush:warning;output:stderr'
            if [[ $engine == 0178-opt ]]; then
                export STRATA_PREFILL_MMQ="${STRATA_PREFILL_MMQ:-0}"
            fi
        fi
        exec "$py" -B "$repo/tools/sycl/qwen4_arc.py" "$action" "$src" "$state" "$assets" --engine "$engine" "$@"
        ;;
    *) usage ;;
esac
