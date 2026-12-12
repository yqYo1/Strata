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
files=(tools/sycl/qwen4_dep_screen.{cpp,sh,py})
for f in "${files[@]}"; do git show "HEAD:$f" | cmp - "$f"; done
[[ $(git -C "$src" rev-parse HEAD) == 3c18849d1ec6a9d737c05a691b0f339f502da6e5 ]]
[[ $(git -C "$src" diff --binary --no-ext-diff HEAD | sha256sum | cut -d' ' -f1) == 407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc ]]
[[ -z $(git -C "$src" ls-files --others) ]]
sha256sum --check --status "$state/strata.sha256" "$state/build-inputs.sha256" "$state/patches.sha256"
printf '%s  %s\n' cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72 "$lib" | sha256sum -c --status
cpu="$state/build/libstrata_kernels_cpu.a"
core="$state/build/libstrata_core.a"
printf '%s  %s\n' 460cfe069164cbad14ab524f8252f5e081b0141fad024abebec0b36fb134a75a "$cpu" 98525920cd5f0beadb779a4d65b2659cf002a66ee61f44a5f52aeffbe70cbfdb "$core" | sha256sum -c --status
compiler=/opt/intel/oneapi/compiler/2026.2/bin/icpx
printf '%s  %s\n' 91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c "$compiler" | sha256sum -c --status
pool="$src/engine/src/kernels/cpu/pool.cpp"
geometry="$state/build/strata_geometry"
for key in ${!STRATA_@}; do unset "$key"; done
inputs=("${files[@]}" "$pool" "$cpu" "$lib" "$core" "$compiler" "$geometry/strata/core/geometry_selected.hpp")
if [[ $1 == build ]]; then
    mkdir "$out"
    python3 -B "${files[2]}" "$pool" >"$out/pool.cpp"
    timeout 90 "$compiler" -static-intel -no-pie -std=c++20 -DNDEBUG -O3 -fp-model=precise \
      -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_Q6K_EXPERTS=1 \
      -DSTRATA_KV_NVFP4=1 -DSTRATA_KV_FP8=1 -I"$src/engine/src/kernels/cpu" -I"$geometry" -I"$src/engine/sycl/include" \
      -I"$src/engine/include" -I"$src/engine/third_party/ggml" "${files[0]}" "$out/pool.cpp" \
      -Wl,--start-group "$cpu" "$lib" "$core" -Wl,--end-group -pthread -o "$out/screen"
    sha256sum "${inputs[@]}" "$out/pool.cpp" "$out/screen" >"$out/receipt"
elif [[ $1 == time ]]; then
    python3 -B "${files[2]}" "$pool" | cmp - "$out/pool.cpp"
    sha256sum "${inputs[@]}" "$out/pool.cpp" "$out/screen" | cmp - "$out/receipt"
    timeout 90 taskset -c 0-5 "$out/screen"
else
    exit 2
fi
