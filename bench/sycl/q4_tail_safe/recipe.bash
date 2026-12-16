#!/bin/bash
set -eo pipefail
export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH CMAKE_PREFIX_PATH PYTHONPATH
source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force >/dev/null
set -u
compiler=/opt/intel/oneapi/compiler/2026.2
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_ADAPTERS_FORCE_LOAD="$compiler/lib/libur_adapter_level_zero_v2.so.0"
export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0
export STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0
export SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0
export UR_LOG_LEVEL_ZERO='level:warning;flush:warning;output:stderr'
case "$1" in
build)
    exec "$compiler/bin/icpx" -O3 -DNDEBUG -std=c++20 -fsycl -fsycl-targets=spir64_gen \
        -fsycl-default-sub-group-size=32 -fsycl-device-code-split=per_kernel -fp-model=precise \
        -Xsycl-target-backend=spir64_gen '-device bmg-g21' -I"$2" bench/sycl/q4_tail_safe/"$3".cpp -o "$2/q4_tail_probe"
    ;;
timing) exec "$2/q4_tail_probe" timing ;;
trace)
    export UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
    export UR_LOG_TRACING='level:info;flush:info;output:stderr'
    exec "$2/q4_tail_probe"
    ;;
*) exit 2 ;;
esac
