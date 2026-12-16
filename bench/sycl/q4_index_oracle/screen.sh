#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -eo pipefail
umask 077
ulimit -c 0
if [[ ${1:-} != --clean ]]; then
    exec /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8 /bin/bash "$0" --clean "$@"
fi
shift
exec 9>"$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
flock -n 9
[[ $(sha256sum /opt/intel/oneapi/2026.2/oneapi-vars.sh | cut -d' ' -f1) == cefd9da8154b6a6321aa9d61b9925dc98131eaecd89f9e0db5782b43067b76ae ]] || exit 1
export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH CMAKE_PREFIX_PATH PYTHONPATH
source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_ADAPTERS_FORCE_LOAD=/opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero_v2.so.0
export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0
export STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0
export STRATA_COPY_ENGINE=0 SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0
unset STRATA_KPROF UR_ENABLE_LAYERS STRATA_TOPK_OLD STRATA_TOPK_CAPACITY_GUARD
unset STRATA_TOPK_ACTIVE_ANY STRATA_TOPK_STREAM STRATA_QSA_TOPK_SCAN
export STRATA_ESIMD_LV=2 UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
if [[ $1 == trace ]]; then
    export UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
    export UR_LOG_TRACING='level:info;flush:info;output:stderr'
fi
exec /usr/bin/python3 -B "$(dirname "$0")/screen.py" "$@"
