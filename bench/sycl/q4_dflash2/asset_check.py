"""Compare exact per-launch CPU asset verification for the measured Unbound pack."""
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from screen import PYTHON, REPO, STATE, SYCL, admit, digest, git, processes, require
import qwen4_arc as launch

ORDER = "ABBABAAB"
MODEL = "unbound"
ASSETS = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b" / launch.DIRECTORY[MODEL]
READY = ASSETS / "strata-v0229/ready.json"
RECEIPT = "5ad9932056b89a5d9fd542c81db7bc5779a90cb36cd630cd50eddae2eebc00a1"
CONVERTER = "d5fbfebbcff2c4eabcab73a75c182bbf8dbcee27ccfb7a8d099ea3b0b82d8ec0"
LOCK = STATE.parent / "post-reboot-tuning-20261007/owned-v0141-measurement.lock"
BYTES = 62880774016


def pin(revision):
    require(git("rev-parse", "HEAD") == revision and not list(processes()), "revision or live worker")
    require(digest(Path(sys.executable)) == PYTHON and Path(launch.__file__) == SYCL / "qwen4_arc.py", "launcher")
    admit(STATE)
    require(digest(READY) == RECEIPT and digest(SYCL / "qwen4_unbound_trunk.py") == CONVERTER, "pack inputs")
    inputs = [READY.parent / p for p in json.loads(READY.read_text())["sha256"]]
    inputs.extend(ASSETS / name for name, _, _ in launch.SHARDS[MODEL])
    require(len(inputs) == 14 and sum(p.stat().st_size for p in inputs) == BYTES, "asset sizes")
    return [(p, p.stat().st_ino, p.stat().st_ctime_ns, p.stat().st_size) for p in inputs]


def rchar():
    return int(Path("/proc/self/io").read_text().split("rchar:", 1)[1].split()[0])


def measure(revision, arm):
    require(arm in ("A", "B"), "arm")
    before = pin(revision)
    clocks = []
    for _ in range(256):
        a = time.monotonic_ns()
        clocks.append(time.monotonic_ns() - a)
    start_bytes = rchar()
    cpu0 = time.process_time_ns()
    start = time.monotonic_ns()
    got = launch.check_launch_assets(ASSETS, MODEL, "qwen4-trunk-pack-v2:" + CONVERTER, parallel=arm == "B")
    wall = time.monotonic_ns() - start
    cpu = time.process_time_ns() - cpu0
    actual = rchar() - start_bytes
    require(got == tuple(ASSETS / name for name, _, _ in launch.SHARDS[MODEL]), "wrong sequence")
    require(actual >= BYTES and before == pin(revision), "missing reads or changed inputs")
    require(wall >= max(10**9, 1000 * max(clocks)) and cpu > 0, "clock or service floor")
    return dict(arm=arm, ns=wall, cpu_ns=cpu, read_chars=actual, tick_ns=max(clocks))


def main():
    revision = git("rev-parse", "HEAD")
    if len(sys.argv) == 4:
        fd = int(sys.argv[3])
        require(os.path.samestat(os.fstat(fd), LOCK.stat()), "inherited lease")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(measure(*sys.argv[1:3])))
        return
    require(len(sys.argv) == 1, "no options")
    rows = []
    with LOCK.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = pin(revision)
        for arm in ORDER:
            out = subprocess.check_output([sys.executable, "-B", __file__, revision, arm, str(lease.fileno())],
                                          cwd=REPO, timeout=240, pass_fds=(lease.fileno(),))
            require(len(out) <= 1024, "output budget")
            row = json.loads(out)
            require(row["arm"] == arm, "order")
            rows.append(row["ns"])
            print(revision, row, flush=True)
        require(before == pin(revision), "comparison inputs changed")
    pairs = [dict(zip(ORDER[i:i + 2], rows[i:i + 2], strict=True)) for i in range(0, len(rows), 2)]
    wins = sum(p["B"] < p["A"] for p in pairs)
    ratio = statistics.median(p["B"] for p in pairs) / statistics.median(p["A"] for p in pairs)
    by_order = [statistics.median(rows[i + delta] for i in indices) /
                statistics.median(rows[i] for i in indices) for delta, indices in ((1, (0, 6)), (-1, (3, 5)))]
    print("parallel wall time", ratio, "order ratios", by_order, "paired wins", wins,
          "eligible", wins >= 3 and max(ratio, *by_order) < 1)


if __name__ == "__main__":
    main()
