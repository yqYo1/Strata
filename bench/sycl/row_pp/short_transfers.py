"""Isolate compute-queue copies and native PP uploads without device observers."""

import fcntl
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import short_watch as watch
from short_watch import check, live, replay, shape, s

# Same active TC and arithmetic. Vary reservation and upload independently.
FIRST = ((3, 2), (1, 0), (1, 2), (3, 0))
ORDER = FIRST + FIRST[::-1]


def guard(work):
    watch.guard(work)
    name = str(HERE.relative_to(s.ROOT))
    check(HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + name), name)


def host_marks(frame, base, span):
    check(1024 < span <= 2048 and not any(x in frame for x in
          (b"ROWSLAB", b"ROWTOKENS", b"ROWPRODUCT", b"ROWCOPY ", b"ROWKEYS ")), "host level only")
    fields = watch.MARK.findall(frame)
    check(len(fields) == frame.count(b"ROWEDGE ") == 80, "host marks")
    seen = {}
    for i, (tag, layer, p, n, ids, weights) in enumerate(fields):
        start = (i % 2) * 1024
        check(tag == b"host" and weights and (int(layer), int(p), int(n)) ==
              (i // 2, base + start, min(1024, span - start)), "active route coverage")
        seen[i // 2, base + start, tag] = (ids, weights)
    return seen


def run(_, unused, overlay, *, work, docs, k, known, marks, plans):
    guard(work)
    arm, upload = ORDER[k]
    check(overlay == live.packed.ORIGINAL, "row-v1 only")
    print("worker", k, arm, upload, flush=True)
    passes = 0
    with s.connect(work, arm, trace=1, upload=upload) as context:
        for seq, idx in enumerate(shape.CASES):
            c = docs[idx]
            sample = {}

            def inspect(frame):
                sample.update(host_marks(frame, c["resume"], c["span"]))
                print("host", k, seq, idx, s.BYTE(repr(sample).encode()), flush=True)

            good = True
            for prime in ([True, False] if c["resume"] else [False]):
                result, plan = shape.visit(context, c, arm, idx, primer=prime, upload=upload,
                                           inspect=None if prime else inspect)
                ref = known.get((idx, prime), result)
                if not shape.compare(ref, result, (k, seq, idx, prime)):
                    good = False
                if not prime:
                    check(plan and sample, "missing active shape")
                    check(plans.setdefault((arm, idx), plan[:5]) == plan[:5], "reservation drift")
                    if seq < 10:
                        print("plan", k, idx, *plan, flush=True)
                    current = result[1], s.BYTE(result[0])
                    if current != watch.FIRST[idx]:
                        print("unmatched", k, seq, idx, current, flush=True)
                        good = False
                    if not watch.compare_marks(k, seq, idx, marks.get(idx, sample), sample):
                        good = False
                if not good:
                    break
                known.setdefault((idx, prime), result)
                if not prime:
                    marks.setdefault(idx, sample)
            if not good:
                break
            passes += 1
    guard(work)
    print("checked", k, arm, upload, passes, flush=True)
    return passes


def main():
    work = Path(os.environ["STRATA_ROW_SUFFIX"]).resolve(strict=True)
    guard(work)
    docs = replay.fixture()
    check(len(shape.CASES) == 26 and shape.CASES.count(9) == 9 and len(set(FIRST)) == 4,
          "frozen sequence")

    def series(exercise):
        known, marks, plans = {}, {}, {}
        failed = set()
        for k, choice in enumerate(ORDER):
            if choice in failed:
                print("skip failed", k, choice, flush=True)
                continue
            n = exercise(live.packed.ORIGINAL, test=run, work=work, docs=docs,
                         k=k, known=known, marks=marks, plans=plans)
            if n != len(shape.CASES):
                failed.add(choice)
        check(not failed, ("changed short PP", sorted(failed)))
        check(len(known) == 14 and len(plans) == 20 and len(marks) == 10, "all inputs")
        for idx in range(10):
            a, b = (plans[arm, idx] for arm in (1, 3))
            check(a[0] > b[0] and a[1:3] == b[1:3] and a[4] < b[4], "loan separation")
    live.main(series)
    guard(work)
    print("short copy comparison complete", flush=True)


if __name__ == "__main__":
    def timeout(*_):
        raise TimeoutError("short route check")
    os.umask(0o077)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(10800)
        main()
        signal.alarm(0)
