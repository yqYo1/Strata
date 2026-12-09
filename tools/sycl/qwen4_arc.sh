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
usage() { echo "Usage: $0 [--engine {v0229,0178}] build | {prepare|serve} [--model unbound] [--mtp] [--engram {ssd,ram}] [--context N] [--fast-prefill | --prefill-chunk N] [--profile {uniform,calibrated}] [--kv {int8,k8v4,q4_0,fp16}] [--spec N] [--spec-min-p P] [--suffix-draft {0,1}] [--mtp-q4 {off,proj,head,all}] [--mtp-hnorm {pooled,stream}]" >&2; exit 2; }
engine=v0229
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
    *) usage ;;
esac
build=$state/build
check_repo_file tools/sycl/qwen4_arc.sh
if [[ -n $patch ]]; then
    check_repo_file "$patch"
fi
check_source() {
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || fail 'wrong upstream source revision'
    [[ -z $(git -C "$src" ls-files --others) ]] || fail 'unexpected files in upstream source directory'
    if [[ -n $patch ]]; then
        git -C "$src" diff --no-ext-diff --binary -U0 HEAD | cmp -s "$repo/$patch" - || fail 'upstream source does not match the committed patch'
    else
        git -C "$src" diff --quiet HEAD || fail 'unmodified upstream source directory has local changes'
    fi
}
build_inputs() {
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
    local recorded current
    recorded=$(cat "$state/build-recipe")
    current=$(git -C "$repo" hash-object "$entry")
    # For v0229, this exact prior launcher uses the same native build arm, source patch,
    # and tool/runtime inputs. Only prepare/serve argument handling changed.
    if [[ $engine == v0229 ]]; then
        [[ $recorded == "$current" || $recorded == 40307c7b23fc197c7b6141fba28f756d3756a2f4 ]] || fail 'build recipe has changed'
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
        [[ ! -e $state/strata.sha256 ]] || { check_build; exit 0; }
        git -C "$upstream" cat-file -e "$rev:engine/sycl/CMakeLists.txt" || fail "fetch upstream $rev first"
        if [[ ! -d $src ]]; then git -C "$upstream" worktree add --detach "$src" "$rev"; fi
        if [[ -n $patch ]] && git -C "$src" diff --quiet HEAD; then git -C "$src" apply --unidiff-zero "$repo/$patch"; fi
        check_source
        load_oneapi
        build_inputs > "$state/build-inputs.sha256"
        timeout -k 10s 180s "$cmake" -S "$src/engine/sycl" -B "$build" -G Ninja \
            -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER="$compiler/bin/icx" -DCMAKE_CXX_COMPILER="$compiler/bin/icpx" \
            -DSTRATA_GEOMETRY=q4_lite -DSTRATA_SYCL_AOT=bmg-g21 \
            -DSTRATA_SYCL_PARITY=OFF -DSTRATA_SYCL_IQ_DECODE_FAST=ON
        timeout -k 20s 2700s "$cmake" --build "$build" --target strata --parallel 6
        check_source
        sha256sum --check --status "$state/build-inputs.sha256" || fail 'build inputs changed'
        printf '%s\n' "$rev" > "$state/build-source"
        git -C "$repo" hash-object "$entry" > "$state/build-recipe"
        sha256sum "$build/strata" > "$state/strata.sha256"
        ;;
    prepare|serve)
        check_repo_file tools/sycl/qwen4_arc.py
        check_repo_file tools/sycl/qwen4_unbound_trunk.py
        check_source
        check_build
        load_oneapi
        if [[ $action == serve ]]; then
            render=/dev/dri/by-path/pci-0000:05:00.0-render
            [[ -r $render && -w $render ]] || fail 'Arc render device is not accessible'
            export UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
            export UR_LOG_VALIDATION='level:warning;flush:warning;output:stderr'
        fi
        exec "$py" -B "$repo/tools/sycl/qwen4_arc.py" "$action" "$src" "$state" "$assets" "$@"
        ;;
    *) usage ;;
esac
