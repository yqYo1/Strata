"""Compare repeated committed scores on the previous short-PP failure, without fitting."""

import fcntl
import math
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import suffix_replay as replay
from suffix_replay import s
from suffix_trial import check, live

ORDER = (1, 3, 2, 2, 3, 1)
CASES = (*range(10), *([5, 9, 0, 9] * 4))


def guard(work):
    replay.validate(work)
    check(HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + str(HERE.relative_to(s.ROOT))),
          "shape controller")


def visit(context, c, arm, idx, *, primer=False, inspect=None, upload=2):
    ids, base = c["ids"], c["resume"]
    end = base + c["span"]
    if primer:
        ids = ids[:base]
        base = 0
        reads = [(0, len(ids)-1, "verify")]
    else:
        reads = [(base, end, "layer"), (end, len(ids)-1, "verify")]
    observed = {}

    def capture(frame, profile, ranges):
        s.dispatch(frame, profile, ranges, chunk=2048 if arm == 2 else 1024, upload=upload)
        if inspect:
            inspect(frame)
        clocks = [l.split() for l in re.findall(rb"^ROWPROCESS (.+)$", frame, re.M)]
        check([l[0] for l in clocks] == [b"pp", b"refill", b"gap", b"tg", b"read_ns"], "phase order")
        (state,) = re.findall(rb"^strata serve: STATE_HASH L=\d+ (.*)$", frame, re.M)
        (gdn,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
        fields = dict(pair.split("=", 1) for pair in state.decode().split())
        fields.update(zip(replay.GDN, gdn.decode().split(), strict=True))
        observed["fields"] = fields
        if not primer:
            layers = live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
            n = c["span"]
            check(layers == [(5, n, 10*n, 10*n)], "attention shape")
            (loan,) = live.numbers(frame, rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
            (reported_upload,) = live.numbers(frame, rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
            observed["plan"] = (*loan, *reported_upload)
            observed["timing"] = tuple(sum(sum(map(int, row[i:j])) for row in clocks[:2])
                                       for i, j in ((1, 2), (2, 4)))

    raw, state, windows, keys = s.step(context, ids, [42] if primer else c["labels"], base,
                                       reads, validate=capture)
    check(all(map(math.isfinite, memoryview(raw).cast("f"))), "nonfinite logit")
    score = s.BYTE(raw)
    variant = -1
    if not primer and idx == replay.TARGET and (state, score) in replay.KNOWN:
        variant = replay.KNOWN.index((state, score))
    print("observed", idx, int(primer), variant, *observed.get("timing", ()), flush=True)
    return (raw, state, windows, keys, observed["fields"]), observed.get("plan")


def compare(ref, current, label):
    a, committed, wins, keys, fields = ref
    raw, state, windows, actual, meta = current
    check(fields.keys() == meta.keys() and [k[:3] for k in keys] == [k[:3] for k in actual], "alignment")
    same = (committed == state, wins == windows, a == raw)
    if not all(same):
        names = [k for k in fields if meta[k] != fields[k]]
        print("difference", label, same, names, flush=True)
        if a != raw:
            for j in range(len(keys)):
                print("delta", label, j, replay.distance(a, raw, j),
                      replay.outcome(a, j), replay.outcome(raw, j), flush=True)
    return all(same)


def run(_, unused, overlay, *, work, docs, worker, anchors, plans):
    guard(work)
    arm = ORDER[worker]
    check(overlay == live.packed.ORIGINAL, "row-v1")
    failures = 0
    print("process", worker, arm, flush=True)
    with s.connect(work, arm) as context:
        for seq, idx in enumerate(CASES):
            c = docs[idx]
            for prime in ([True, False] if c["resume"] else [False]):
                current, plan = visit(context, c, arm, idx, primer=prime)
                if plan:
                    key = (arm != 1, idx)
                    if key not in plans:
                        print("allocation", *key, *plan, flush=True)
                    check(plans.setdefault(key, plan) == plan, "loan and transfer equality")
                key = (0 if prime else arm, idx, prime)
                if key not in anchors:
                    print("first", key, current[1], s.BYTE(current[0]), flush=True)
                ref = anchors.setdefault(key, current)
                failures += not compare(ref, current, (worker, seq, key))
    guard(work)
    print("finished", worker, failures, flush=True)
    return failures


def main():
    work = Path(os.environ["STRATA_ROW_SUFFIX"]).resolve(strict=True)
    guard(work)
    docs = replay.fixture()
    check(len(CASES) == 26 and CASES.count(9) == 9 and
          sum(bool(docs[i]["resume"]) for i in CASES) == 16, "replay order")

    def series(exercise):
        anchors, plans = {}, {}
        failures = [
            exercise(live.packed.ORIGINAL, test=run, work=work, docs=docs, worker=k,
                     anchors=anchors, plans=plans)
            for k in range(len(ORDER))
        ]
        check(len(anchors) == 34 and len(plans) == 20, "coverage")
        for idx in range(10):
            small, large = (plans[b, idx] for b in (False, True))
            check(large[0] < small[0] and large[1:3] == small[1:3] and large[4] > small[4], "loan separation")
        # Changing capacity alone must not change the arithmetic. Changing
        # subchunk shape can affect the oneMKL reduction tree.
        loan = [compare(anchors[1, i, False], anchors[3, i, False], ("loan", i)) for i in range(10)]
        shape = [i for i in range(10) if anchors[2, i, False][:4] != anchors[3, i, False][:4]]
        print("replay", failures, loan, "shape differences", shape, flush=True)
        check(not any(failures) and all(loan), "active state, window or score changed")
    live.main(series)
    guard(work)


if __name__ == "__main__":
    def timeout(*_):
        raise TimeoutError("single-chunk replay")
    os.umask(0o077)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(5400)
        main()
        signal.alarm(0)
