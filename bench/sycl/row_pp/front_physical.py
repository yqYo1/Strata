"""Load the frozen short corpus under the source lock for a CPU-only replay."""

import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_labels as labels
from front_labels import LOCK, ROOT, check, replay, s, unit

FILES = ("front_physical.py", "suffix_physical.py", "suffix_decode.py")


def guard():
    labels.guard(full=True)
    for file in FILES:
        path = HERE / file
        key = str(path.relative_to(ROOT))
        check(path.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + key), key)


def main():
    guard()
    docs = replay.fixture()
    wire = json.dumps(docs, sort_keys=True, separators=(",", ":")).encode()
    check(0 < len(wire) <= 1 << 20 and s.BYTE(wire) == s.WIRE, "corpus")
    python = Path.home() / ".local/share/strata-sycl/quality-venv/bin/python"
    check(s.digest(python) == "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410", "python")
    env = dict(HOME=str(Path.home()), LANG="C.UTF-8", PATH="/usr/bin:/bin", HF_HUB_OFFLINE="1",
               OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="6", OMP_NUM_THREADS="6")
    subprocess.run([python, "-IB", HERE / "suffix_physical.py", sys.argv[1]],
                   env=env, input=wire, check=True, timeout=28800)
    guard()


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("physical replay")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(29400)
        main()
        signal.alarm(0)
