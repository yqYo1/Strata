#!/usr/bin/env bash
# One bounded, source-pinned CPU screen. Native model and GPU paths are never launched.
set -euo pipefail
export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
unset LD_LIBRARY_PATH LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH CMAKE_PREFIX_PATH PYTHONPATH
umask 077
cd "$(dirname "$0")"
state="$HOME/.local/state/strata-sycl"
exec 9>"$state/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
flock -n 9
if pgrep -x strata; then exit 1; fi
rev=$(git rev-parse HEAD)
check_source() {
    test "$rev" = "$(git rev-parse HEAD)"
    for f in screen.bash inputs.sha256 short_cpu.cpp short_cpu.hpp short_cpu_bench.cpp; do
        test "$(git rev-parse "$rev:bench/sycl/q4_short_cpu/$f")" = "$(git hash-object "$f")"
    done
    sha256sum --check --status inputs.sha256
}
check_source
model="$HOME/.local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229"
cd "$model"
printf '%s\n' 'db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8  pack/native_experts.txt' \
    '2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd  trunk40.gguf' | sha256sum --check --status
cd - >/dev/null
before=$(stat -c '%d:%i:%s:%y:%z' "$model/trunk40.gguf")
d=$(mktemp -d /tmp/strata-q4-tiny-cpu-XXXXXXXX)
echo "$d"
echo "$rev" >"$d/revision"
export TMPDIR=$d
compiler=/opt/intel/oneapi/compiler/2026.2
export LD_LIBRARY_PATH="$compiler/lib"
timeout -k 10 180 "$compiler/bin/icpx" -std=c++20 -O3 -ffp-model=precise -ffp-contract=off \
    -march=znver3 -mtune=znver3 -mavx2 -mf16c -mfma -pthread short_cpu{,_bench}.cpp -o "$d/screen"
check_source
sha256sum "$d/screen" | tee "$d/screen.sha256"
stat -c '%s' "$d/screen"
for i in 0 1; do
    check_source
    test "$(cat "$d/revision")" = "$rev"
    sha256sum --check --status "$d/screen.sha256"
    test "$before" = "$(stat -c '%d:%i:%s:%y:%z' "$model/trunk40.gguf")"
    timeout -k 10 240 taskset -c 0-5 "$d/screen" "$model/trunk40.gguf" "$i" | tee "$d/$i.log"
done
test "$before" = "$(stat -c '%d:%i:%s:%y:%z' "$model/trunk40.gguf")"
check_source
