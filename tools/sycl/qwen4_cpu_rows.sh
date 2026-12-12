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
printf '%s  %s\n' cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72 "$lib" 1353e9bdd29a7295c7226bf6c63abccce056d8cac31f112e5cdbecc3f28c2769 /usr/bin/g++ | sha256sum -c --status
if [[ $1 == build ]]; then
    mkdir "$out"
    timeout 60 g++ -no-pie -std=c++20 -O3 -march=znver3 -I"$src/engine/include" "${files[0]}" "$lib" -o "$out/rows"
    sha256sum "${files[@]}" "$lib" "$out/rows" >"$out/receipt"
elif [[ $1 == time ]]; then
    sha256sum "${files[@]}" "$lib" "$out/rows" | cmp - "$out/receipt"
    timeout 90 taskset -c 3 "$out/rows"
else
    exit 2
fi
