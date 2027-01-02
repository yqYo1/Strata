"""Transfer directions on ordinary USM after the separate export test."""

import fcntl
from pathlib import Path
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from prefill_overlap import inputs
from run import IC, LOCK, ROOT, check, command, digest, env, git

CPP = HERE / "h2d_control.cpp"
LIB = Path("/usr/lib/x86_64-linux-gnu/libze_loader.so.1")
TOOLS = {
    LIB: "739cc99cf40fdd53a2d7f33525d0516f2b625da5d5f8b7c45639f3954998fac7",
}


def source():
    inputs()
    for path in (CPP, Path(__file__).resolve()):
        rel = str(path.relative_to(ROOT))
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + rel), rel)
    for path, sha in TOOLS.items():
        check(digest(path) == sha, path)


def validate(log,mode):
    check(not re.search("validation.*error|device lost|ZE_RESULT_ERROR|fatal",log,re.I),"validation")
    check(mode or "urEnqueueUSMMemcpy" in log,"trace")
    check(mode or "urEnqueueKernelLaunch" in log, "kernel trace")
    clocks = re.findall(r"^clock (\d+)$", log, re.M)
    check(len(clocks) == 1 and int(clocks[0]) > 0, "clock pairs")
    print("clock_ns", mode, clocks[0], flush=True)
    rows = re.findall(r"^path (\d+) (\d+) (\S+) (\S+) (\d+) (\d+) (\d+) (\d+)$",log,re.M)
    print("checked", mode, len(log), len(rows), flush=True)
    for row in rows:
        print("sample", mode, *row, flush=True)
    expected = "012345" + ("012345234501450123" if mode == 2 else "321054105432543210" if mode == 3 else "")
    check(re.findall("^PASS$",log,re.M)==["PASS"] and "".join(row[0] for row in rows)==expected,
          "transfer order")
    for _, n, issue, wall, *_ in rows:
        check(int(n)==240*(1920*1024 if mode else 256) and math.isfinite(float(issue))
              and 0<float(issue)/1000<=float(wall)+0.005<10000, "transfer receipt")
    if mode >= 2:
        rates = []
        for arm in "012345":
            times = [float(r[3]) for r in rows[6:] if r[0] == arm]
            check(len(times) == 3 and min(times) >= 1 and min(times) * 1e4 > int(clocks[0]), "sample coverage")
            rates.append(int(rows[0][1]) / (statistics.median(times) * 1e6))
        print("GB/s", mode, *rates, flush=True)
        return rates


def trial(mode, target, environment):
    child = environment.copy()
    if not mode:
        child.update(UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
                     UR_LOG_TRACING="level:info;flush:info;output:stderr")
    elif mode >= 2:
        child.pop("UR_ENABLE_LAYERS")
    start = int(time.time())
    print("phase", mode, start, flush=True)
    try:
        data = command([target, str(mode)], target.parent, child, 120)
    except subprocess.TimeoutExpired as e:
        print((e.stdout or b"")[-512:], flush=True)
        raise
    finally:
        journal = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                          text=True, timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",
                            journal, re.I), "driver")
    return validate(data, mode)


def main():
    source()
    environment = env()
    tmp = Path(tempfile.mkdtemp(prefix="strata-row-h2d-"))
    target = tmp / "component"
    print("build", sys.argv[1], tmp, flush=True)
    command([IC + "/bin/icpx", "-O3", "-std=c++20", "-march=znver3", "-fsycl",
             "-fsycl-targets=spir64_gen", "-fsycl-device-code-split=per_kernel",
             "-Xsycl-target-backend=spir64_gen", "-device bmg-g21",
             "-I" + str(ROOT / "include"), CPP, LIB, "-o", target], tmp, environment, 300)
    record = target.stat().st_size, digest(target)
    print("product", *record, flush=True)

    def verify():
        source()
        check(list(tmp.iterdir()) == [target] and not target.is_symlink()
              and (target.stat().st_size, digest(target)) == record, "test binary")

    rates = []
    verify()
    for mode in range(4):
        row = trial(mode, target, environment)
        verify()
        if mode >= 2:
            rates.append(row)
    check(len(rates) == 2, "independent order pair")
    print("BCS recovery", all(r[1] > 5.832 for r in rates), flush=True)
    print("PP transfer checks complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
