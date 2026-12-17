"""Isolated copy service cost for the G16 exchange histogram."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "q4_dflash2"))
from screen import STATE, REPO, admit, check_journal, digest, git, processes, require

root = STATE.parent
exe = root / "q4copy16"
lock = (root / "post-reboot-tuning-20261007/owned-v0141-measurement.lock").open("r+")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
require(os.getcwd() == str(REPO) and git("rev-parse", "HEAD") == git("rev-parse", "@{u}")
        and not git("status", "--porcelain"), "unpublished or dirty")
admit(STATE)
require(not list(processes()) and subprocess.run(["pgrep", "-x", "q4copy16|icpx|ninja"]).returncode == 1,
        "busy")
env = dict(PATH="/usr/bin:/bin", HOME=str(Path.home()), LC_ALL="C.UTF-8")
setup = """set -e
source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export UR_ADAPTERS_FORCE_LOAD=/opt/intel/oneapi/compiler/2026.2/lib/libur_adapter_level_zero_v2.so.0
export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0
export STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0
export SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0 STRATA_COPY_ENGINE=0
export UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
exec "$@"
"""
cmd = ["/bin/bash", "-c", setup, "copy"]
if sys.argv[1:] == ["build"]:
    require(not os.path.lexists(exe), "existing build")
    subprocess.run(cmd + ["/opt/intel/oneapi/compiler/2026.2/bin/icpx", "-std=c++17", "-O2",
                          "-fsycl", str(HERE / "copy.cpp"), "-o", str(exe)],
                   env=env, timeout=120, check=True)
    print(git("rev-parse", "HEAD"), exe.stat().st_size, digest(exe))
else:
    require(sys.argv[1:] == ["run"], "action")
    rev, size, sha = (HERE / "identity").read_text().split()
    git("merge-base", "--is-ancestor", rev, "HEAD")
    git("diff", "--exit-code", rev, "HEAD", "--", str(HERE), "tools/sycl",
        "bench/sycl/q4_dflash2", ":(exclude)bench/sycl/q4_copy_budget/identity")
    require(exe.is_file() and not exe.is_symlink() and exe.stat().st_size == int(size)
            and digest(exe) == sha, "fixture")
    start = int(time.time())
    try:
        subprocess.run(cmd + [str(exe)], env=env, check=True, timeout=120, pass_fds=(lock.fileno(),))
    finally:
        check_journal(start)
