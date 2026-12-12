#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH=/usr/bin:/bin LC_ALL=C
unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH
exec 9>"$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
flock -n 9
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
out=$2
files=(tools/sycl/qwen4_ram_screen.{cpp,sh})
for f in "${files[@]}"; do git show "HEAD:$f" | cmp - "$f"; done
compiler=/opt/intel/oneapi/compiler/2026.2/bin/icpx
printf '%s  %s\n' 91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c "$compiler" | sha256sum -c --status
inputs=("${files[@]}" "$compiler")
if [[ $1 == build ]]; then
    mkdir "$out"
    "$compiler" -std=c++20 -O3 -static-intel -no-pie -march=znver3 -pthread "${files[0]}" -o "$out/screen"
    sha256sum "${inputs[@]}" "$out/screen" >"$out/receipt"
elif [[ $1 == time ]]; then
    sha256sum "${inputs[@]}" "$out/screen" | cmp - "$out/receipt"
    shift 2; timeout 90 "$out/screen" "$@"
else
    exit 2
fi
