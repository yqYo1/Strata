#!/bin/bash
set -euo pipefail
export PATH=/usr/bin:/bin LC_ALL=C
exec 9>>"$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
flock -n 9
rev=$1
dir=bench/sycl/q4_mixed
compiler=/opt/intel/oneapi/compiler/2026.2
model=$HOME/.local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M
t=$model/strata-v0229/trunk40.gguf
s=$model/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf
slice() {
    local actual
    actual=$(dd if="$1" bs=1M iflag=skip_bytes,count_bytes skip=$(($2+148*512*$3)) count=$((64*512*$3)) status=none | sha256sum)
    test "${actual%% *}" = "$4"
}
src=/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel
state=/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
check() {
    test "$(git -C "$src" rev-parse HEAD)" = 3c18849d1ec6a9d737c05a691b0f339f502da6e5
    test "$(git -C "$src" diff --cached --binary | sha256sum | cut -d' ' -f1)" = 2583371cac5b80cca1006b307d26c41d56ec74e413de4d25bfec1e80f13b6e38
    git -C "$src" diff --quiet
    test -z "$(git -C "$src" ls-files --others -- engine/include engine/src/quant)"
    test "$(cat "$state/build-revision")" = aba8448186e58489877d4a75259b18a3432e6eb0
    test "$(git rev-parse "$rev:tools/sycl/qwen4_dflash2_build.json")" = "$(git rev-parse f1bbc2cf4f:tools/sycl/qwen4_dflash2_build.json)"
    git diff --quiet "$rev" -- tools/sycl bench/sycl/q4_dflash2
    sha256sum -c --quiet <<'HASH'
91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c  /opt/intel/oneapi/compiler/2026.2/bin/icpx
118879f7f60f675a2796b10a19e8f58e66e503163fdab7ecb80f89412abcc3eb  /opt/intel/oneapi/compiler/2026.2/bin/compiler/clang-23
9719b3f27190525761f2b8fd999e51da668a9ca0af2b5706de677d7517fe916a  /opt/intel/oneapi/compiler/2026.2/lib/libimf.so
999f130b17e1fe405d738f22202c00f92fbce86139e2b9c9c3f6068e5cd2a582  /opt/intel/oneapi/compiler/2026.2/lib/libsvml.so
cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build/libstrata_quant.a
e676521008be671b21f1cf087ae5307b2deee358473d77b356cdc84400534be4  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build-inputs.sha256
84f0fa0321070b89d4825d127e5e99f7fad1ce71d864739dd08e9e6d6067e572  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/patches.sha256
ad9c7cecc1abde5f9da20189dad25b53bf0ff1c6abd7cfed5545455bbd7b1fc7  /usr/bin/g++
c532b1934378fc6526caa247656a2fe3d699a2a8c3c4fab7e3531a0a8d0c41a6  /usr/libexec/gcc/x86_64-linux-gnu/13/cc1plus
63b1b31a8ea86adbbbe209d1de827379be1b2706f32b4b0c23b738b4a531f983  /usr/bin/as
41e1b3cc98a1248d89ed85d25eb2b89cc198e6b84827d4ca0d11c08c57a90426  /usr/bin/ld
HASH
    sha256sum --check --status "$state/build-inputs.sha256" "$state/patches.sha256"
    test "$(dpkg-query -W -f='${Version} ' binutils g++-13 libc6-dev libstdc++-13-dev)" = '2.42-4ubuntu2.12 13.3.0-6ubuntu2~24.04.2 2.39-0ubuntu8.13 13.3.0-6ubuntu2~24.04.2 '

    test "$(git rev-parse HEAD)" = "$rev"
    git merge-base --is-ancestor "$rev" origin/perf/q4-df2-panel
    test -z "$(git status --porcelain)"
    git diff --quiet "$rev" -- "$dir" docs/QWEN4_ARC.md tools/sycl/qwen4_arc_gpu.sha256
    sha256sum --check --quiet tools/sycl/qwen4_arc_gpu.sha256
    sha256sum --check --quiet <<'HASH'
122651d7860e67d17f01ac0b44f12d4532fb341fa85f6e8837e562da1aa0c038  /opt/intel/oneapi/2026.2/lib/libumf.so.1
abfb194cb3711ee1dd86136271b8529ef8890003b3788e0bb401becf46854844  /opt/intel/oneapi/compiler/2026.2/lib/libsycl.so
b276ed65d8e8a25f4e6a0cc5241ff370fcc446f77d4e33c607ea91e9549102b4  /opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero_v2.so.0
1749e35d6f21f1a15e732ab34e12aff9976380abbd64bbd840e21099b99a3582  /opt/intel/oneapi/compiler/2026.2/lib/libur_loader.so.0
HASH
    slice "$t" 6200838144 2176 4cb65cbd20d123c85b244653a13bce279010b1e530648a5de17fbed140985494
    slice "$t" 6489270272 2176 3ad1eb26203d5623e73b13ff022c7680c17d34aaa848b60f83d90db3b2145140
    slice "$s" 5005455328 1152 aeda7b344271535d2ddac13b563ebc949be7ff8c31b787bf8c12150d09d27065
}
ulimit -c 0
check
out=$(mktemp -d /tmp/strata-q4-gumix-XXXXXXXX)
echo "$rev $out"
timeout 180 "$compiler/bin/icpx" -std=c++20 -fsycl -O3 -Xarch_host -fno-associative-math -ffp-contract=off -fsycl-targets=spir64 \
    -Xarch_host -march=znver3 -pthread "$dir/decode.cpp" "$state/build/libstrata_quant.a" -o "$out/screen"
sha256sum "$out/screen" | tee "$out/build.sha256"
stat -c %s "$out/screen"
for mode in trace profile clean; do
    check
    sha256sum --check "$out/build.sha256"
    extra=()
    if [[ $mode == trace ]]; then
        extra=(UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
            'UR_LOG_TRACING=level:info;flush:info;output:stderr'
            'UR_LOG_VALIDATION=level:warning;flush:warning;output:stderr')
    fi
    (ulimit -f 32768
     exec timeout -k 10 120 env -i PATH=/usr/bin:/bin HOME="$HOME" LC_ALL=C \
        LD_LIBRARY_PATH=/opt/intel/oneapi/2026.2/lib:/opt/intel/oneapi/2026.2/opt/compiler/lib ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
        UR_ADAPTERS_FORCE_LOAD="$compiler/lib/libur_adapter_level_zero_v2.so.0" \
        UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0 \
        STRATA_COPY_ENGINE=0 STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0 \
        SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0 'UR_LOG_LEVEL_ZERO=level:warning;flush:warning;output:stderr' \
        "${extra[@]}" "$out/screen" "$t" "$s" "$mode") >"$out/$mode" 2>&1
    grep -E '^(device |routed |checked |legacy |profile |gate |pool |time |decode PASS)' "$out/$mode"
    grep -q '^decode PASS$' "$out/$mode"
    test "$(grep -c '^checked ' "$out/$mode")" = 4
    if grep -E 'UR_RESULT_ERROR|SYCL exception|device lost|mismatch' "$out/$mode"; then exit 1; fi
    if [[ $mode == trace ]]; then
        test "$(grep -c '<--- urEnqueueKernelLaunch.*UR_RESULT_SUCCESS' "$out/$mode")" = 9
    elif [[ $mode == profile ]]; then
        test "$(grep -c '^profile ' "$out/$mode")" = 24
    else
        test "$(grep -c '^time ' "$out/$mode")" = 24
        test "$(grep -c '^pool ' "$out/$mode")" = 24
    fi
done
