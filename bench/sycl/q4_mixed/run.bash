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
    actual=$(dd if="$1" bs=1M iflag=skip_bytes,count_bytes skip=$(($2+148*512*$3)) count=$((32*512*$3)) status=none | sha256sum)
    test "${actual%% *}" = "$4"
}
check() {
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
    slice "$t" 6200838144 2176 1ba786707abe525b8cc0186a08de8819f37135ee4a516e30cd2b9ec05298daef
    slice "$t" 6489270272 2176 aafd5fe34156720f6b551341902dea71bc945e8349e1e3c125719febb2961a23
    slice "$s" 5005455328 1152 75e709bf0cf06d2b639829c440c6825598815e752b8ffffb079057c73b3a849c
    slice "$s" 5159669728 1680 e5ff1e4c569c0f1a8958621bde9d8fd979c01e6bb84083f66cb4c41aca024634
}
ulimit -c 0
check
out=$(mktemp -d /tmp/strata-q4-gumix-XXXXXXXX)
echo "$rev $out"
timeout 180 "$compiler/bin/icpx" -std=c++20 -fsycl -O3 -ffp-contract=off -fsycl-targets=spir64 \
    -Xarch_host -mf16c "$dir/decode.cpp" -o "$out/screen"
sha256sum "$out/screen" | tee "$out/build.sha256"
stat -c %s "$out/screen"
for mode in trace clean; do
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
    grep -E '^(device |checked |time |decode PASS)' "$out/$mode"
    grep -q '^decode PASS$' "$out/$mode"
    test "$(grep -c '^checked ' "$out/$mode")" = 5
    if grep -E 'UR_RESULT_ERROR|SYCL exception|device lost|mismatch' "$out/$mode"; then exit 1; fi
    if [[ $mode == trace ]]; then
        test "$(grep -c '<--- urEnqueueKernelLaunch.*UR_RESULT_SUCCESS' "$out/$mode")" = 5
    else
        test "$(grep -c '^time ' "$out/$mode")" = 30
    fi
done
