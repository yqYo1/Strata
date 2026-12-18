"""Compare activation and weight reuse for CPU expert jobs on the verified overlay."""
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import HERE, ROOT, HOME, LOCK, IC, check, command, digest, env, git, guard

BASE = "c389795f2eaab3429e56b116d656d53b9173e587"
MODEL = HOME / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/row-mmap-bondn7mq"
READY = "7c0ba39cfd96f9fe667e1015951889e29d1cc103c9733a82bf44d655768a349b"


def main():
    guard(overlay=True)
    git(ROOT, "merge-base", "--is-ancestor", BASE, sys.argv[1])
    headers = "include/strata/sycl/"
    for dep in ("layout", "handoff"):
        name = headers + "qwen4_row_" + dep + ".hpp"
        check(git(ROOT, "show", BASE + ":" + name) == (ROOT / name).read_bytes(), dep)
    reference = git(ROOT, "show", BASE + ":" + headers + "qwen4_row_decode.hpp")
    prior = reference.replace(b"qwen4_row::decode", b"qwen4_row::prior")

    trace = os.environ.get("STRATA_ROW_ROUTES")
    policy = os.environ.get("STRATA_ROW_POLICY")=="1"
    check(not policy or trace,"policy needs captured routes")

    def stamps():
        if trace:
            check(digest(Path(trace))=="0723855e14971322041bd835d05e5892706dedec4478a59e356ba0c3f20d2ebb","replay")
        return {p.name: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                for p in MODEL.iterdir() for s in [p.stat()]}

    frozen = stamps()
    check(digest(MODEL / "ready.json") == READY, "overlay")
    files = json.loads((MODEL / "ready.json").read_bytes())["files"]
    for name, sha in files.items():
        check(digest(MODEL / name) == sha, name)
    check(stamps() == frozen, "changed model")
    environment = env()
    tmp = Path(tempfile.mkdtemp(prefix="strata-cpu-pair-"))
    print(tmp, flush=True)
    target = tmp / "component"
    old = tmp / "prior.hpp"
    old.write_bytes(prior)
    guard(overlay=True)
    command([IC+"/bin/icpx", "-O3", "-std=c++20", "-march=znver3", "-fp-model=precise",
             "-ffp-contract=off", "-pthread", "-I", tmp, "-I", ROOT / headers,
             HERE / "pair.cpp", "-o", target], tmp, environment, 120)

    def identity():
        return {p.name: (p.stat().st_size, digest(p)) for p in sorted(tmp.iterdir())}

    record = identity()
    print(record, flush=True)
    check(set(record) == {"component", "prior.hpp"}, "products")
    for order in (0, 1):
        guard(overlay=True)
        check(identity() == record and old.read_bytes() == prior and stamps() == frozen, "inputs")
        args = [target, MODEL, str(order)] + ([trace] if trace else [])
        log = command(args + (["policy"] if policy else []), tmp, environment, 180)
        print(log, flush=True)
        lines = iter(log.splitlines())
        if trace:
            counts = (5210,5210,5265,5265) if policy else (6835,5210,6226,5007)
            for mode in (3,2,1,0,0,1,2,3)*2:
                arm = mode ^ (3 if order else 0)
                row = next(lines).split()
                check(row[:3]==["pool",str(arm),str(counts[arm])] and
                      len(row)==4 and 0<float(row[3])<180000,"pool sample")
            check(list(lines)==["PASS"],"receipt")
            continue
        for layer in (0, 5):
            for workers in (1, 5):
                row = next(lines).split()
                check(row[:3] == ["us", str(layer), str(workers)] and len(row) == 23 and
                      all(0 < float(t) < 1e6 for t in row[3:]), "timing")
        check(list(lines) == ["PASS"], "receipt")
    guard(overlay=True)
    check(identity() == record and stamps() == frozen and old.read_bytes() == prior, "final inputs")
    target.unlink()
    old.unlink()
    tmp.rmdir()
    print("closed", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
