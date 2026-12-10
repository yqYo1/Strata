#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 yayoi
# SPDX-License-Identifier: MIT
# Build and run the unified single-binary Strata SYCL engine (Flash-Next + Qwen4 0178-opt).
set -euo pipefail

repo=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
entry=$repo/tools/sycl/unified_arc.sh
upstream=/home/yayoi/ghq/github.com/Niko1221/Strata
q4_rev=3c18849d1ec6a9d737c05a691b0f339f502da6e5
ggml_dir=/home/yayoi/ghq/github.com/ggml-org/llama.cpp/.worktree/dep-ggml-3cf-xe-e32-20261011
tla_dir=/home/yayoi/ghq/github.com/intel/sycl-tla/.worktree/strata-native16-87f

oneapi=/opt/intel/oneapi/setvars.sh
compiler=/opt/intel/oneapi/compiler/2026.2
mkl_lib=/opt/intel/oneapi/mkl/2026.2/lib
adapter=$compiler/lib/libur_adapter_level_zero_v2.so
cmake=/usr/bin/cmake
ninja=/usr/bin/ninja
lock=/tmp/strata-sycl-gpu.lock

state=$HOME/.local/state/strata-sycl/unified-arc
q4_src=$upstream/.worktree/unified-arc-q4-lite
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

patches=()
while IFS= read -r _p; do
    [[ -n $_p ]] && patches+=("$_p")
done < <(cd "$repo" && LC_ALL=C ls -1 tools/sycl/patches/0[1-9]-*.patch | LC_ALL=C sort)
patches+=("tools/sycl/unified/06-engine-module-entry.patch")

patch_manifest() {
    (cd "$repo" && sha256sum "${patches[@]}")
}

build_inputs() {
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
    sha256sum --check --status "$state/build-inputs.sha256" || fail 'build inputs have changed'
    sha256sum --check --status "$state/strata.sha256" || fail 'unified binary has changed'
    patch_manifest | cmp -s "$state/patches.sha256" - || fail 'committed patches changed; rebuild unified'
}

[[ $# -ge 1 ]] || usage
action=$1
shift
mkdir -p -- "$state" "$out_build"

case $action in
    build)
        [[ $# == 0 ]] || usage
        exec 9>"$lock"
        flock -n 9 || fail 'another Strata measurement or server owns the lock'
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
        [[ -d $ggml_dir ]] || fail "missing pinned ggml dir: $ggml_dir"
        [[ -d $tla_dir ]] || fail "missing pinned sycl-tla dir: $tla_dir"
        git -C "$upstream" cat-file -e "$q4_rev:engine/sycl/CMakeLists.txt" || fail "fetch upstream $q4_rev first"
        if [[ ! -d $q4_src ]]; then
            git -C "$upstream" worktree add --detach "$q4_src" "$q4_rev"
        fi
        if git -C "$q4_src" diff --quiet HEAD && [[ -z $(git -C "$q4_src" ls-files --others) ]]; then
            for p in "${patches[@]}"; do
                git -C "$q4_src" apply --index "$repo/$p" || fail "patch failed to apply: $p"
            done
        fi
        patch_manifest > "$state/patches.sha256"
        git -C "$q4_src" diff --no-ext-diff --binary HEAD | sha256sum | awk '{print $1}' > "$state/q4-src-diff.sha256"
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
        "$compiler/bin/icpx" -O3 -std=c++20 -I"$repo/include" \
            "$repo/src/unified/model_detect.cpp" \
            "$repo/src/program/unified_main.cpp" \
            "$out_build/embedded_engines.S" \
            -ldl -Wl,-rpath,"$rpath" \
            -o "$out_build/strata"

        sha256sum --check --status "$state/build-inputs.sha256" || fail 'build inputs changed'
        git -C "$repo" rev-parse HEAD > "$state/build-fork-rev"
        printf '%s\n' "$q4_rev" > "$state/build-q4-source"
        git -C "$repo" hash-object "$entry" > "$state/build-recipe"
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
