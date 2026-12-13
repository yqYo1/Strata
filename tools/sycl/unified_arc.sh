#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
# Build and run the unified single-binary Strata SYCL engine (Flash-Next + Qwen4 0178-opt).
set -euo pipefail
umask 077

repo=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
entry=$repo/tools/sycl/unified_arc.sh
upstream=/home/yayoi/ghq/github.com/Niko1221/Strata
q4_rev=3c18849d1ec6a9d737c05a691b0f339f502da6e5
ggml_dir=/home/yayoi/ghq/github.com/ggml-org/llama.cpp/.worktree/dep-ggml-3cf-xe-e32-20261011
tla_dir=/home/yayoi/ghq/github.com/intel/sycl-tla/.worktree/strata-native16-87f

oneapi=/opt/intel/oneapi/2026.2/oneapi-vars.sh
compiler=/opt/intel/oneapi/compiler/2026.2
mkl_lib=/opt/intel/oneapi/mkl/2026.2/lib
adapter=$compiler/lib/libur_adapter_level_zero_v2.so.0
cmake=/usr/bin/cmake
ninja=/usr/bin/ninja
lock=$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock

state=$HOME/.local/state/strata-sycl/unified-arc-checked
q4_src=$upstream/.worktree/unified-arc-q4-lite-checked
fn_build=$state/build-flash-next
q4_build=$state/build-q4-lite
out_build=$state/build

fail() { echo "Unified Arc: $*" >&2; exit 1; }
usage() {
    echo "Usage: $0 build | detect --model <path> | run [--model <path> | --native <gguf> --pack <dir>] [engine args...]" >&2
    exit 2
}
check_repo_file() {
    local p=$1
    [[ $(git -C "$repo" hash-object "$repo/$p") == "$(git -C "$repo" rev-parse "HEAD:$p")" ]] || fail "commit $p first"
}

check_repo_file tools/sycl/unified_arc.sh
check_repo_file tools/sycl/qwen4_arc_source.sh
# shellcheck source=qwen4_arc_source.sh
source "$repo/tools/sycl/qwen4_arc_source.sh"

# Include the actual Flash-Next sources and each registered dependency.
# The direct invocation and native modules use the same pinned toolchain.
check_unified_inputs() {
    local baseline=$1 dir revision
    local targets=(CMakeLists.txt cmake src include tools/sycl/unified_arc.sh tools/sycl/qwen4_arc_source.sh tools/sycl/unified "${patches[@]}")
    [[ $baseline =~ ^[0-9a-f]{40}$ ]] || fail 'invalid build revision'
    git -C "$repo" cat-file -e "$baseline^{commit}" || fail 'build revision is unavailable'
    git -C "$repo" diff --quiet "$baseline" -- "${targets[@]}" || fail 'changed unified source'
    [[ -z $(git -C "$repo" ls-files --others --exclude-standard -- "${targets[@]}") ]] || fail 'extra unified source'
    for dir in "$ggml_dir" "$tla_dir"; do
        if [[ $dir == "$ggml_dir" ]]; then
            revision=3cf03257f219afbe7334045ff7c6a06ac68c627d
        else
            revision=87f6850680a580654b9ea2c80dbc01aeb36ad231
        fi
        [[ $(git -C "$dir" rev-parse HEAD) == "$revision" ]] || fail 'wrong dependency revision'
        [[ -z $(git -C "$dir" status --porcelain) ]] || fail 'changed dependency'
    done
}

check_unified_source() {
    local applied
    applied=$(qwen4_source_digest "$q4_src" "$q4_rev" "$repo" "${patches[@]}") || fail 'patch replay failed'
    [[ $applied == "$(cat "$state/q4-src-diff.sha256")" ]] || fail 'changed Qwen4 source'
}

patches=("${qwen4_patches[@]}")
patches+=("tools/sycl/unified/06-engine-module-entry.patch")

patch_manifest() {
    (cd "$repo" && sha256sum "${patches[@]}")
}

build_inputs() {
    (cd "$repo" && sha256sum tools/sycl/qwen4_arc_source.sh)
    sha256sum "$oneapi" "$compiler/bin/icx" "$compiler/bin/icpx" "$compiler/bin/compiler/clang-23" \
        "$cmake" "$ninja" /usr/bin/ocloc "$adapter" "$compiler/lib/libsycl.so" \
        "$compiler/lib/libur_loader.so" "$mkl_lib/libmkl_sycl_blas.so"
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
    export STRATA_COPY_ENGINE="${STRATA_COPY_ENGINE:-0}"
    export STRATA_PREFILL_MMQ="${STRATA_PREFILL_MMQ:-0}"
    export SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0
    export UR_LOG_LEVEL_ZERO='level:warning;flush:warning;output:stderr'
}

check_build() {
    [[ -f $state/strata.sha256 && -f $state/build-inputs.sha256 && -f $state/patches.sha256 ]] || fail 'run build first'
    [[ $(cat "$state/build-q4-source") == "$q4_rev" ]] || fail 'Qwen4 source revision changed'
    [[ $(cat "$state/build-recipe") == "$(git -C "$repo" hash-object "$entry")" ]] || fail 'build recipe changed'
    check_unified_inputs "$(cat "$state/build-fork-rev")"
    check_unified_source
    build_inputs | cmp -s "$state/build-inputs.sha256" - || fail 'build inputs have changed'
    [[ $(stat -c %s "$out_build/strata") == "$(cat "$state/strata.size")" ]] || fail 'unified size changed'
    sha256sum "$out_build/strata" | cmp -s "$state/strata.sha256" - || fail 'unified binary has changed'
    patch_manifest | cmp -s "$state/patches.sha256" - || fail 'committed patches changed; rebuild unified'
}

[[ $# -ge 1 ]] || usage
action=$1
shift
mkdir -p -- "$state" "$out_build"

mkdir -p -- "$(dirname -- "$lock")"
exec 9>"$lock"
flock -n 9 || fail 'another Strata measurement or server owns the lock'
case $action in
    build)
        [[ $# == 0 ]] || usage
        for p in "${patches[@]}"; do check_repo_file "$p"; done
        for p in tools/sycl/unified_arc.sh include/strata/unified/model_detect.hpp \
                 src/unified/model_detect.cpp src/program/unified_main.cpp \
                 CMakeLists.txt cmake/sycl_backend.cmake cmake/sycl_vllm_xe2_native16.cmake \
                 src/program/generate.cpp; do
            check_repo_file "$p"
        done
        if [[ -e $state/strata.sha256 ]]; then
            check_build
            exit 0
        fi
        baseline=$(git -C "$repo" rev-parse HEAD)
        check_unified_inputs "$baseline"
        git -C "$upstream" cat-file -e "$q4_rev:engine/sycl/CMakeLists.txt" || fail "fetch upstream $q4_rev first"
        if [[ ! -d $q4_src ]]; then
            git -C "$upstream" worktree add --detach "$q4_src" "$q4_rev"
        fi
        if git -C "$q4_src" diff --quiet HEAD && [[ -z $(git -C "$q4_src" ls-files --others) ]]; then
            for p in "${patches[@]}"; do
                git -C "$q4_src" apply --index "$repo/$p" || fail "patch failed to apply: $p"
            done
        fi
        applied=$(qwen4_source_digest "$q4_src" "$q4_rev" "$repo" "${patches[@]}") || fail 'patch replay failed'
        patch_manifest > "$state/patches.sha256"
        printf '%s\n' "$applied" > "$state/q4-src-diff.sha256"
        load_oneapi
        build_inputs > "$state/build-inputs.sha256"
        rpath="$compiler/lib:$mkl_lib"

        echo "=== [1/3] Building Flash-Next engine module (libstrata_engine_flash_next.so) ==="
        timeout -k 10s 180s "$cmake" -S "$repo" -B "$fn_build" -G Ninja \
            -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER="$compiler/bin/icx" -DCMAKE_CXX_COMPILER="$compiler/bin/icpx" \
            -DCMAKE_BUILD_RPATH="$rpath" \
            -DSTRATA_ENABLE_SYCL=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF \
            -DSTRATA_BUILD_ENGINE_MODULE=ON \
            -DSTRATA_CPU_ARCH=znver3 -DSTRATA_NATIVE_EXPERTS=ON \
            -DSTRATA_GGML_DIR="$ggml_dir" \
            -DSTRATA_SYCL_VLLM_XE2_NATIVE16=ON -DSYCL_TLA_SOURCE_DIR="$tla_dir" \
            -DSTRATA_SYCL_PREFILL_NATIVE_COPY=ON -DSTRATA_SYCL_AOT_DOUBLE_GRF=OFF \
            -DSTRATA_SYCL_DEVICE_ARCH="" \
            -DSTRATA_BUILD_TESTS=OFF -DSTRATA_SYCL_TESTS=OFF -DSTRATA_WERROR=OFF
        timeout -k 20s 2700s "$cmake" --build "$fn_build" --target strata_engine_flash_next --parallel 6

        echo "=== [2/3] Building Qwen4 0178-opt engine module (libstrata_engine_q4_lite.so) ==="
        timeout -k 10s 180s "$cmake" -S "$q4_src/engine/sycl" -B "$q4_build" -G Ninja \
            -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_COMPILER="$compiler/bin/icx" -DCMAKE_CXX_COMPILER="$compiler/bin/icpx" \
            -DCMAKE_BUILD_RPATH="$rpath" \
            -DSTRATA_GEOMETRY=q4_lite -DSTRATA_SYCL_AOT=bmg-g21 \
            -DSTRATA_CPU_ARCH=znver3 \
            -DSTRATA_SYCL_PARITY=OFF -DSTRATA_SYCL_IQ_DECODE_FAST=ON \
            -DSTRATA_BUILD_ENGINE_MODULE=ON
        timeout -k 20s 2700s "$cmake" --build "$q4_build" --target strata_engine_q4_lite --parallel 6

        echo "=== [3/3] Linking unified single-binary strata (embedding both AOT engine modules) ==="
        fn_so="$fn_build/libstrata_engine_flash_next.so"
        q4_so="$q4_build/libstrata_engine_q4_lite.so"
        [[ -f $fn_so && -f $q4_so ]] || fail "missing built engine module(s)"
        cat > "$out_build/embedded_engines.S" <<EOF
.section .rodata
.balign 4096
.globl strata_embedded_flash_next_start
.globl strata_embedded_flash_next_end
strata_embedded_flash_next_start:
.incbin "$fn_so"
strata_embedded_flash_next_end:

.balign 4096
.globl strata_embedded_q4_lite_start
.globl strata_embedded_q4_lite_end
strata_embedded_q4_lite_start:
.incbin "$q4_so"
strata_embedded_q4_lite_end:

.section .note.GNU-stack,"",@progbits
EOF
        timeout -k 10s 300s "$compiler/bin/icpx" -O3 -std=c++20 -I"$repo/include" \
            "$repo/src/unified/model_detect.cpp" \
            "$repo/src/program/unified_main.cpp" \
            "$out_build/embedded_engines.S" \
            -ldl -Wl,-rpath,"$rpath" \
            -o "$out_build/strata"

        build_inputs | cmp -s "$state/build-inputs.sha256" - || fail 'build inputs changed'
        check_unified_inputs "$baseline"
        check_unified_source
        patch_manifest | cmp -s "$state/patches.sha256" - || fail 'changed build patches'
        printf '%s\n' "$baseline" > "$state/build-fork-rev"
        printf '%s\n' "$q4_rev" > "$state/build-q4-source"
        git -C "$repo" hash-object "$entry" > "$state/build-recipe"
        stat -c %s "$out_build/strata" > "$state/strata.size"
        sha256sum "$out_build/strata" > "$state/strata.sha256"
        ls -lh "$out_build/strata"
        cat "$state/strata.sha256"
        ;;
    detect)
        check_build
        exec "$out_build/strata" --detect-only "$@"
        ;;
    run)
        check_build
        load_oneapi
        render=/dev/dri/by-path/pci-0000:05:00.0-render
        [[ -r $render && -w $render ]] || fail 'Arc render device is not accessible'
        export UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
        export UR_LOG_VALIDATION='level:warning;flush:warning;output:stderr'
        exec "$out_build/strata" "$@"
        ;;
    *)
        usage
        ;;
esac
