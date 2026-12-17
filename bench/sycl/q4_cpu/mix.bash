#!/bin/bash
set -euo pipefail
export PATH=/usr/bin:/bin LC_ALL=C
cd "$(git rev-parse --show-toplevel)"
src=/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel
dir=bench/sycl/q4_cpu
state=/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
compiler=/opt/intel/oneapi/compiler/2026.2
check() {
    test "$(git rev-parse HEAD)" = "$rev"
    git merge-base --is-ancestor "$rev" origin/perf/q4-df2-panel
    git diff --quiet "$rev" -- "$dir"/mix.{cpp,bash} docs/QWEN4_ARC.md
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
}
model=/home/yayoi/.local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229
cd "$model"
sha256sum -c <<'MODEL'
fe484b6fa33a1e400ad4fc07b7c997a666137cb023dbd02de165f931754f625d  ../Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf
2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd  trunk40.gguf
db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8  pack/native_experts.txt
MODEL
cd - >/dev/null
rev=$1
check
out=$(mktemp -d /tmp/strata-mix-XXXXXXXX)
echo "$rev $out"
env -i PATH=/usr/bin:/bin LC_ALL=C "$compiler/bin/icpx" -std=c++20 -O3 -DNDEBUG \
    -fp-model=precise -mavx2 -mfma -mf16c -ffp-contract=fast -march=znver3 -mtune=znver3 \
    -pthread -no-pie "$dir/mix.cpp" "$state/build/libstrata_quant.a" -o "$out/screen"
sha256sum "$out/screen" | tee "$out/build.sha256"
stat -c %s "$out/screen"
check
sha256sum -c "$out/build.sha256"
ulimit -c 0
env -i PATH=/usr/bin:/bin LC_ALL=C LD_LIBRARY_PATH="$compiler/lib" taskset -c 0-5 "$out/screen" "$model/trunk40.gguf" "$model/../Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf"
