"""PP upload probe. Only the worker's own temporary allocations are mapped."""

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

CPP = HERE / "map_upload.cpp"
LIB = Path("/usr/lib/x86_64-linux-gnu/libze_loader.so.1")
ORDER = "0123123023013012"
TOOLS = {
    Path("/usr/include/linux/dma-buf.h"): "01b82c25b8b8b5d287422010374e6f84082795af8d0a53d760aabda938681dd3",
    LIB: "739cc99cf40fdd53a2d7f33525d0516f2b625da5d5f8b7c45639f3954998fac7",
}


def source():
    inputs()
    for path in (CPP, Path(__file__).resolve()):
        rel = str(path.relative_to(ROOT))
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + rel), rel)
    for path, sha in TOOLS.items():
        check(digest(path) == sha, path)


def validate(data, mode):
    check(not re.search(r"validation.*error|device lost|ZE_RESULT_ERROR|fatal", data, re.I),
          "submission error")
    check(mode or all(name in data for name in ("urEnqueueUSMMemcpy", "urEnqueueKernelLaunch")),
          "UR validation trace")
    order = "0123" + (ORDER if mode == 2 else ORDER[::-1] if mode == 3 else "")
    n = 448 << 20 if mode else 64 << 10
    props = re.findall(r"^export (\d+)$", data, re.M)
    storage = re.findall(r"^storage (\d+) (-?\d+)$", data, re.M)
    rows = re.findall(r"^trial (\d+) (\d+) (\d+) (\S+) (\d+) (\d+) (\d+) (\d+) (-?\d+)$", data, re.M)
    clocks = re.findall(r"^clock_ns (\d+)$", data, re.M)
    print("measured", mode, props, storage, len(data), "clock_ns", clocks, flush=True)
    for row in rows:
        print("sample", mode, *row, flush=True)
    check(len(clocks) == 1 and int(clocks[0]) > 0, "clock overhead")
    check(len(props) == len(storage) == 1 and int(props[0]) & 2 and int(storage[0][0]) == n + 131072,
          "DMA-BUF support and allocation")
    check(re.findall(r"^PASS$", data, re.M) == ["PASS"] and "".join(r[0] for r in rows) == order
          and len(rows) == data.count("trial "), "path count or order")
    for j, (_, nonce, length, wall, *_) in enumerate(rows, 1):
        check(int(nonce) == j and int(length) == n and math.isfinite(float(wall))
              and 0 < float(wall) < 5e6, "PP upload sample")
    if mode >= 2:
        rates = []
        for arm in "0123":
            times = [float(r[3]) for r in rows[4:] if r[0] == arm]
            check(len(times) == 4 and min(times) >= 5000 and int(clocks[0]) < min(times) * 10,
                  "sample coverage or timer overhead")
            rates.append(n / (statistics.median(times) * 1000))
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
        data = command([target, str(mode)], target.parent, child, 180)
    finally:
        journal = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                          text=True, timeout=30)
        check(not re.search(r"gpu hang|gpu reset|devcoredump|xe 0000:05:00.0:.*(reset|wedged|\*error\*)",
                            journal, re.I), "driver")
    return validate(data, mode)


def main():
    source()
    environment = env()
    tmp = Path(tempfile.mkdtemp(prefix="strata-row-map-"))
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
    print("candidates", [a for a in (2, 3) if all(
        r[a] > max(r[0], r[1], 1.65) for r in rates)], flush=True)
    print("PP transfer checks complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
