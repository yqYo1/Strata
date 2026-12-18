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
src=/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel
state=/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
slice() {
    local actual
    actual=$(dd if="$1" bs=1M iflag=skip_bytes,count_bytes skip="$2" count=$((32*$3)) status=none | sha256sum)
    test "${actual%% *}" = "$4"
}
check() {
    test "$(stat -c '%d %i %s %y %z' "$s" "$t")" = "$files"
    test -z "$(git -C "$src" ls-files --others -- engine/include/strata/artifact)"
    test "$(sha256sum "$state/build/strata_geometry/strata/core/geometry_selected.hpp"|cut -d' ' -f1)" = 9c24bc264428144c8248ecfcbd9628509a5ba536caaf784bef8d0e70ecc96278
    test "$(sha256sum "$src/engine/sycl/include/strata/kernels/iq_dequant_expert.hpp"|cut -d' ' -f1)" = 1445ee5a5845e31669bf5977cae6b5422a2924d7c48aafac0fa35dc8a843ea8a
    test "$(git -C "$src" rev-parse HEAD)" = 3c18849d1ec6a9d737c05a691b0f339f502da6e5
    test "$(git -C "$src" diff --cached --binary | sha256sum | cut -d' ' -f1)" = 6f44b954ce1fe2f03522c15a905979bce6efd7be61b196be0ba52e367b8c4c99
    git -C "$src" diff --quiet
    test -z "$(git -C "$src" ls-files --others -- engine/include engine/src/quant)"
    test "$(cat "$state/build-revision")" = 5561b5de7190d9a0ace10b77c3a3959e3d32326f
    test "$(git rev-parse "$rev:tools/sycl/qwen4_dflash2_build.json")" = "$(git rev-parse 314e99fa4668dd147bc011f92453c49865e8b596:tools/sycl/qwen4_dflash2_build.json)"
    git diff --quiet "$rev" -- tools/sycl bench/sycl/q4_dflash2
    sha256sum -c --quiet <<'HASH'
91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c  /opt/intel/oneapi/compiler/2026.2/bin/icpx
118879f7f60f675a2796b10a19e8f58e66e503163fdab7ecb80f89412abcc3eb  /opt/intel/oneapi/compiler/2026.2/bin/compiler/clang-23
9719b3f27190525761f2b8fd999e51da668a9ca0af2b5706de677d7517fe916a  /opt/intel/oneapi/compiler/2026.2/lib/libimf.so
999f130b17e1fe405d738f22202c00f92fbce86139e2b9c9c3f6068e5cd2a582  /opt/intel/oneapi/compiler/2026.2/lib/libsvml.so
0dfb23c5a84aa4f27a8a1fd64f74b1e9d9a37a3d2b1c8b740d62c22c6c9a1a09  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build/libstrata_kernels.a
207b7a40b570819cc92fd2a0c8d1e5cfdf5e92a4465811b1072e5594e992c715  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build/libstrata_core.a
460cfe069164cbad14ab524f8252f5e081b0141fad024abebec0b36fb134a75a  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build/libstrata_kernels_cpu.a
739cc99cf40fdd53a2d7f33525d0516f2b625da5d5f8b7c45639f3954998fac7  /usr/lib/x86_64-linux-gnu/libze_loader.so
cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build/libstrata_quant.a
e676521008be671b21f1cf087ae5307b2deee358473d77b356cdc84400534be4  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/build-inputs.sha256
2e7b9c1a4607662b250127f10252c3e7a27518942779b43da716876f25157508  /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/patches.sha256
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
    git diff --quiet "$rev" -- "$dir" "$dir"/../4[35]-*.patch docs/QWEN4_ARC.md tools/sycl/qwen4_arc_gpu.sha256
    sha256sum --check --quiet tools/sycl/qwen4_arc_gpu.sha256
    sha256sum --check --quiet <<'HASH'
122651d7860e67d17f01ac0b44f12d4532fb341fa85f6e8837e562da1aa0c038  /opt/intel/oneapi/2026.2/lib/libumf.so.1
abfb194cb3711ee1dd86136271b8529ef8890003b3788e0bb401becf46854844  /opt/intel/oneapi/compiler/2026.2/lib/libsycl.so
b276ed65d8e8a25f4e6a0cc5241ff370fcc446f77d4e33c607ea91e9549102b4  /opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero_v2.so.0
1749e35d6f21f1a15e732ab34e12aff9976380abbd64bbd840e21099b99a3582  /opt/intel/oneapi/compiler/2026.2/lib/libur_loader.so.0
HASH
    slice "$s" 1342141664 589824 d3cbe68718bd3aebf9f523d57608b1c6949f3d54b028642d2a5c5f78c73c22ca
    slice "$t" 1342147840 1114112 607769ed05c8aa7f6afc71141c2e8581396d12f360650b3c34949019548c13b7
    slice "$t" 1630579968 1114112 67c294724bdbe79ede50bf6a8d102768e02542000ea48adede3828a1c3610fe9
    slice "$t" 1120832768 860160 0b72453fefdbb531ea3bc30557c360368658d205ef0b276808770c3bb8b45f93
    slice "$s" 3859466720 589824 3d9557fd85a592d72abca7c8bf9e360ea0611741d5b5a82cb710a568477101dc
    slice "$t" 4656390656 1114112 a192ddabdd5c0e177f169eb9e91526013030af361583c68332d87835c7d56ded
    slice "$t" 4944822784 1114112 ffd8c3cdb3eebb1004eaf1015c56cfd3442429c74537198ec88d8b7a79cdc256
    slice "$t" 4504281600 589824 e1ff76b865136ddc39f4136858990c83a5609b986e8bac358807a867e5b72a10
}
ulimit -c 0
files=$(stat -c '%d %i %s %y %z' "$s" "$t")
sha256sum --check --quiet <<'HASH'
5b85653f2ecdbec051d060903dc86557311f6ebe3f4c33afe57fbeef02f97bce  /usr/bin/openssl
2785b623b3867b92d9c996b65b475a2e7ea048fd62155b80db5fbc1ead88b05e  /usr/lib/x86_64-linux-gnu/libcrypto.so.3
HASH
test "$(openssl dgst -sha256 -r "$s"|cut -d' ' -f1)" = fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d
test "$(openssl dgst -sha256 -r "$t"|cut -d' ' -f1)" = 2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd
check
out=$(mktemp -d /tmp/strata-q4-gumix-XXXXXXXX)
echo "$rev $out"
overlay=$out/input
header=engine/include/strata/kernels/cpu/native_expert.hpp
cpu=engine/src/kernels/cpu/q4_decode_mixed.cpp
mkdir -p "$overlay/$(dirname "$header")" "$overlay/$(dirname "$cpu")"
cp "$src/$header" "$overlay/$header"
(cd "$overlay"
 git apply --include="$header" "$OLDPWD/$dir/../43-qwen4-mixed-layout.patch"
 git apply --include="$cpu" "$OLDPWD/$dir/../45-qwen4-mixed-cpu.patch"
 test -s "$cpu"
 grep -q up_format "$header")
inc=(-I"$overlay/engine/include" -I"$state/build/strata_geometry" -I"$src/engine/include" -idirafter "$src/engine/sycl/include")
"$compiler/bin/icpx" -std=c++20 -O3 -march=znver3 -ffp-contract=off -fno-associative-math "${inc[@]}" -c "$overlay/$cpu" -o "$overlay/cpu.o"
timeout 900 "$compiler/bin/icpx" -std=c++20 -fsycl -O3 -Xarch_host -fno-associative-math -ffp-contract=off -fsycl-targets=spir64_gen -fsycl-device-code-split=per_kernel -fsycl-max-parallel-link-jobs=5 -Xsycl-target-backend=spir64_gen "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt" \
    -Xarch_host -march=znver3 -pthread "${inc[@]}" "$dir/decode.cpp" "$overlay/cpu.o" "$state/build/libstrata_core.a" /usr/lib/x86_64-linux-gnu/libze_loader.so "$state/build/libstrata_quant.a" -o "$out/screen"
sha256sum "$out/screen" | tee "$out/build.sha256"
sha256sum "$overlay/$cpu" "$overlay/$header" "$overlay/cpu.o"
rm "$overlay/$cpu" "$overlay/$header" "$overlay/cpu.o"
find "$overlay" -depth -type d -empty -delete
stat -c %s "$out/screen"
check
sha256sum --check "$out/build.sha256"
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
     exec timeout -k 10 420 env -i PATH=/usr/bin:/bin HOME="$HOME" LC_ALL=C \
        LD_LIBRARY_PATH=/opt/intel/oneapi/2026.2/lib:/opt/intel/oneapi/2026.2/opt/compiler/lib ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
        UR_ADAPTERS_FORCE_LOAD="$compiler/lib/libur_adapter_level_zero_v2.so.0" \
        UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0 \
        STRATA_COPY_ENGINE=0 STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0 \
        SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0 'UR_LOG_LEVEL_ZERO=level:warning;flush:warning;output:stderr' \
        "${extra[@]}" "$out/screen" "$t" "$s" "$mode") >"$out/$mode" 2>&1
    grep -E '^(device |checked |match |time |decode PASS)' "$out/$mode"
    grep -q '^decode PASS$' "$out/$mode"
    test "$(grep -c '^match ' "$out/$mode")" = 80
    if [[ $mode == trace ]]; then
        test "$(grep -c '<--- urEnqueueKernelLaunch.*UR_RESULT_SUCCESS' "$out/$mode")" = 640
        test "$(grep -c '<--- urEnqueueCommandBufferExp.*UR_RESULT_SUCCESS' "$out/$mode")" = 80

    fi
    if grep -E 'UR_RESULT_ERROR|SYCL exception|device lost|mismatch' "$out/$mode"; then exit 1; fi
done
