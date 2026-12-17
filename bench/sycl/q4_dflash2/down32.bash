#!/bin/bash
set -euo pipefail
export PATH=/usr/bin:/bin LC_ALL=C
cd "$(git rev-parse --show-toplevel)"
src=/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel
dir=bench/sycl/q4_dflash2
check() {
    test "$(git rev-parse HEAD)" = "$rev"
    git merge-base --is-ancestor "$rev" origin/perf/q4-df2-panel
    git diff --quiet "$rev" -- "$dir"/down32.{cpp,bash} docs/QWEN4_ARC.md
    test "$(git -C "$src" rev-parse HEAD)" = 3c18849d1ec6a9d737c05a691b0f339f502da6e5
    test "$(git -C "$src" diff --cached --binary | sha256sum | cut -d' ' -f1)" = d48ca1d9996d795a2c30bc7ffb349279ecca8458c7928988d287f20794a00ff2
    git -C "$src" diff --quiet
    test -z "$(git -C "$src" ls-files --others -- engine/include engine/src/quant)"
    sha256sum -c --quiet <<'HASH'
ad9c7cecc1abde5f9da20189dad25b53bf0ff1c6abd7cfed5545455bbd7b1fc7  /usr/bin/g++
c532b1934378fc6526caa247656a2fe3d699a2a8c3c4fab7e3531a0a8d0c41a6  /usr/libexec/gcc/x86_64-linux-gnu/13/cc1plus
63b1b31a8ea86adbbbe209d1de827379be1b2706f32b4b0c23b738b4a531f983  /usr/bin/as
41e1b3cc98a1248d89ed85d25eb2b89cc198e6b84827d4ca0d11c08c57a90426  /usr/bin/ld
HASH
    test "$(dpkg-query -W -f='${Version} ' binutils g++-13 libc6-dev libstdc++-13-dev)" = '2.42-4ubuntu2.12 13.3.0-6ubuntu2~24.04.2 2.39-0ubuntu8.13 13.3.0-6ubuntu2~24.04.2 '
}
model=/home/yayoi/.local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229
cd "$model"
sha256sum -c <<'MODEL'
2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd  trunk40.gguf
db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8  pack/native_experts.txt
MODEL
cd - >/dev/null
rev=$1
check
out=$(mktemp -d /tmp/strata-down32-XXXXXXXX)
echo "$rev $out"
env -i PATH=/usr/bin:/bin LC_ALL=C g++ -std=c++17 -O3 -mavx2 -mfma -mf16c -DNDEBUG \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$src/engine/include" \
    "$dir/down32.cpp" "$src"/engine/src/quant/x86/{act,dot}_avx2.cpp -o "$out/screen"
sha256sum "$out/screen" | tee "$out/build.sha256"
stat -c %s "$out/screen"
check
sha256sum -c "$out/build.sha256"
ulimit -c 0
env -i PATH=/usr/bin:/bin LC_ALL=C taskset -c 3 "$out/screen" "$model/trunk40.gguf"
