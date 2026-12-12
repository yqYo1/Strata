#!/usr/bin/env bash
set -eo pipefail
umask 077
exec 9>"$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
flock -n 9
export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH CMAKE_PREFIX_PATH PYTHONPATH
source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_ADAPTERS_FORCE_LOAD=/opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero_v2.so.0
export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0
export STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0
export SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0 STRATA_ESIMD_LV=2 STRATA_PROMPT_ATTN_ESIMD=1
unset STRATA_SCORES_MULTI STRATA_QSA_EARLY_EXIT STRATA_TOPK_OLD STRATA_TOPK_STREAM STRATA_ATTN_LANECELL STRATA_SYCL_QSA_CHUNK_DOWN STRATA_ATTN_RS STRATA_PRIVATE_B60_DECODE_LAYOUT
unset STRATA_ESIMD_DBG STRATA_KPROF UR_ENABLE_LAYERS
if [[ $1 == check ]]; then
    export UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
    export UR_LOG_TRACING='level:info;flush:info;output:stderr'
fi
exec python3 -B tools/sycl/qwen4_decode_index.py "$@"
