#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH=/usr/bin:/bin LC_ALL=C
unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH
exec 9>"$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
flock -n 9
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
out=$2
src="$HOME/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt"
state="$HOME/.local/state/strata-sycl/qwen4-arc-0178-opt"
lib="$state/build/libstrata_quant.a"
files=(tools/sycl/qwen4_cpu_rows.{cpp,sh})
for f in "${files[@]}"; do git show "HEAD:$f" | cmp - "$f"; done
[[ $(git -C "$src" rev-parse HEAD) == 3c18849d1ec6a9d737c05a691b0f339f502da6e5 ]]
[[ $(git -C "$src" diff --binary --no-ext-diff HEAD | sha256sum | cut -d' ' -f1) == 407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc ]]
[[ -z $(git -C "$src" ls-files --others) ]]
sha256sum --check --status "$state/strata.sha256" "$state/build-inputs.sha256" "$state/patches.sha256"
printf '%s  %s\n' cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72 "$lib" | sha256sum -c --status
cpu="$state/build/libstrata_kernels_cpu.a"
core="$state/build/libstrata_core.a"
printf '%s  %s\n' 460cfe069164cbad14ab524f8252f5e081b0141fad024abebec0b36fb134a75a "$cpu" 98525920cd5f0beadb779a4d65b2659cf002a66ee61f44a5f52aeffbe70cbfdb "$core" | sha256sum -c --status
if [[ $1 == build ]]; then
    mkdir "$out"
    timeout 60 /opt/intel/oneapi/compiler/2026.2/bin/icpx -static-intel -no-pie -std=c++20 -O3 -march=znver3 -I"$src/engine/include" "${files[0]}" "$cpu" "$lib" "$core" -pthread -o "$out/rows"
    sha256sum "${files[@]}" "$lib" "$out/rows" >"$out/receipt"
elif [[ $1 == time ]]; then
    sha256sum "${files[@]}" "$lib" "$out/rows" | cmp - "$out/receipt"
    unset STRATA_NO_DOT_X4
    for mode in 0 1 1 0; do
        echo "x4=$mode"
        STRATA_DOT_X4=$mode timeout 20 taskset -c 3 "$out/rows" 2>"$out/times" | sha256sum
        cat "$out/times"
        echo
    done
else
    exit 2
fi
