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
files=(tools/sycl/qwen4_plan_screen.{cpp,sh,py})
for f in "${files[@]}"; do git show "HEAD:$f" | cmp - "$f"; done
[[ $(git -C "$src" rev-parse HEAD) == 3c18849d1ec6a9d737c05a691b0f339f502da6e5 ]]
[[ $(git -C "$src" diff --binary --no-ext-diff HEAD | sha256sum | cut -d' ' -f1) == 407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc ]]
[[ -z $(git -C "$src" ls-files --others) ]]
sha256sum --check --status "$state/strata.sha256" "$state/build-inputs.sha256" "$state/patches.sha256"
compiler=/opt/intel/oneapi/compiler/2026.2/bin/icpx
printf '%s  %s\n' 91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c "$compiler" | sha256sum -c --status
source_file="$src/engine/sycl/src/core/expert_source.cpp"
inputs=("${files[@]}" "$source_file" "$compiler")
if [[ $1 == build ]]; then
    mkdir "$out"
    python3 -B "${files[2]}" "$source_file" >"$out/plan.cpp"
    "$compiler" -std=c++20 -O3 -static-intel -no-pie -Itools/sycl "$out/plan.cpp" -o "$out/screen"
    sha256sum "${inputs[@]}" "$out/plan.cpp" "$out/screen" >"$out/receipt"
elif [[ $1 == time ]]; then
    python3 -B "${files[2]}" "$source_file" | cmp - "$out/plan.cpp"
    sha256sum "${inputs[@]}" "$out/plan.cpp" "$out/screen" | cmp - "$out/receipt"
    timeout 90 taskset -c 0 "$out/screen"
else
    exit 2
fi
