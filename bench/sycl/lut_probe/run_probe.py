"""Isolated B570 TG mixed projection screen, no model or server changes."""
import fcntl
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from run import ROOT, LOCK, IC, check, command, digest, env, git, guard


def verify():
    guard(overlay=True)
    for path in (HERE/"decode.cpp", HERE/"run_probe.py", ROOT/"docs/QWEN4_ARC.md"):
        rel = path.relative_to(ROOT)
        check(path.read_bytes() == git(ROOT, "show", f"{sys.argv[1]}:{rel}"), rel)


def main():
    verify()
    environment = env()
    start = int(time.time())
    with tempfile.TemporaryDirectory(prefix="strata-lut-tg-") as tmp:
        target = Path(tmp)/"component"
        log = command([IC+"/bin/icpx", "-O3", "-std=c++20", "-march=znver3",
                       "-fp-model=precise", "-ffp-contract=off", "-fsycl",
                       "-fsycl-targets=spir64_gen", "-fsycl-device-code-split=per_kernel",
                       "-Xsycl-target-backend=spir64_gen",
                       "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
                       "-I", ROOT/"include/strata/sycl", HERE/"decode.cpp", "-o", target],
                      tmp, environment, 240)
        print(log, flush=True)

        def identity():
            verify()
            return target.stat().st_size, digest(target)

        record = identity()
        check(record == (524616, "8e9bc0982cf911dc48bc96db60eafad30c906a7f7a9a81ef57f46614e899b7df"),
              ("replication binary", record))
        print(sys.argv[1], record, flush=True)
        for mode, order in [(-1,"0123"), (0,"01233210"), (1,"32100123")]:
            check(identity() == record, "binary")
            out = command([target, str(mode)], tmp, environment, 120)
            print("order", mode, out, sep="\n", flush=True)
            check(identity() == record, "binary")
            lines = iter(out.splitlines())
            for arm in order:
                for m in ("1","2","4"):
                    row = next(lines).split()
                    if mode == -1:
                        check(row == ["pass",arm,m], row)
                    else:
                        check(row[:3] == ["us",arm,m] and len(row)==5 and
                              all(0 < float(x) < 1e6 for x in row[3:]), row)
            check(next(lines,None) is None, "trailing")
            journal = command(["journalctl","-k","--since",f"@{start}","--quiet","--no-pager"],
                              tmp, environment, 20)
            import re
            check(not re.search(r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                                journal, re.I), journal[:500])


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
