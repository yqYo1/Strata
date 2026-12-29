"""Check original short PP against direct products, with and without replay."""

import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import packed_build as build
import replay_trial as base
from replay_trial import s, check, live, replay

REVISION = "4d036c569ca65526ad402ebf4a5c7eedf0eb1868"
PRODUCTS = {
    "generate.cpp": [
        1035335,
        "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"
    ],
    "generate.o": [
        2423696,
        "7f7d51cd81ced13cbef3b62120c037a31295cf12161600096877bb81bebf395c"
    ],
    "late_prefill.hpp": [
        22222,
        "e6483e79cdb485fa2f19e050d557376644302873060ee2c2f78501c727b98d03"
    ],
    "strata": [
        167895072,
        "cafdbcee10c0c49d1dea9de8a1e796dbd2e8cf73ef502c22d4e13918d4dd6263"
    ],
    "sweep.cpp": [
        25110,
        "af2523f8de794531ef8596ac47b224147fa2c9a88f3e6746a4a2951ab9a2b677"
    ],
    "sweep.o": [
        774032,
        "ac7bfed5631bbbe1af2c855a417b7b4f0f65d6ce3b8debb759a1d60fe98b9df5"
    ]
}
PAIRS = ((0, 0), (2, 0), (0, 2), (2, 2), (4, 2), (2, 4), (4, 4))
SHORT = (0, 1, 5, 9)
# Per-request committed state and four aligned logit rows (one for a primer)
# from the independent, pre-treatment 208-segment replay.
EXPECTED = {
    "check": "e1d9556a0a9350091a585b277689d0744c74612638e7894a561a4f6607302c9f",
    "time": "a92f3e5270ef3f4260820043de71b044db16f68d3ae39de89fa0de07b25428a0",
}


def guard(work):
    replay.validate(None)
    for path in (HERE, base.HERE):
        name = str(path.relative_to(s.ROOT))
        check(path.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + name), name)
    build.identity(work, REVISION, PRODUCTS)


def capture(frame, clocks, evidence, *, n, arm, audit, slot):
    marks = re.findall(rb"^ROWPACKED (.*)$", frame, re.M)
    if not n:
        check(not marks, "packed path on primer")
        return
    (row,) = marks
    g, d, mode, groups, gates, downs, hits, padded = map(int, row.split())
    check(
        (g, d) == PAIRS[arm]
        and mode == int(audit)
        and 40 <= groups <= hits == n * 8 * 40
        and (gates, downs) == (groups if g else 0, groups if d else 0)
        and hits <= padded <= groups * 1088 * 8
        and padded % 32 == 0,
        ("packed coverage", row),
    )
    check(groups == sum(l[1] for l in evidence) if audit else not evidence, "replay group count")
    pp, refill = (list(map(int, c[1:4])) for c in clocks[:2])
    check(min(pp + refill) >= 0 and pp[0] >= 1_000_000, "PP timer or clock")
    slot.append(((groups, hits, padded), (*pp, *refill)))


def run(_, unused, overlay, *, work, docs, worker, arm, audit, indices, anchors, plans):
    guard(work)
    negative = worker < 0
    check(overlay == live.packed.ORIGINAL, "row-v1")
    print("process", worker, arm, audit, indices, flush=True)
    with s.connect(work, 3, replay_sentinel=negative, packed=(arm, audit)) as context:
        for seq, idx in enumerate(indices):
            c = docs[idx]
            for prime in [True, False] if c["resume"] else [False]:
                slot = []

                def receive(frame, clocks, evidence):
                    capture(
                        frame, clocks, evidence, n=0 if prime else c["span"], arm=arm, audit=audit, slot=slot
                    )

                print("entry", worker, seq, idx, int(prime), flush=True)
                current, plan, faults = base.visit(
                    context, c, idx, primer=prime, negative=negative, trace=audit, hook=receive
                )
                if not prime:
                    ((shape, clocks),) = slot
                    check(plan and plans.setdefault(idx, (plan, shape)) == (plan, shape), "PP work changed")
                    print("packed", worker, arm, seq, idx, c["span"], *shape, *plan, *clocks, flush=True)
                key = (idx, prime)
                ref = anchors.setdefault(key, current)
                matches = base.compare(ref, current, (worker, seq, key))
                check(matches and not faults, ("PP repeat or replay discrepancy", faults))
    guard(work)
    print("finished", worker, flush=True)


def main():
    work = Path(os.environ["STRATA_ROW_REPLAY"]).resolve(strict=True)
    phase = os.environ["STRATA_ROW_PACKED_PHASE"]
    check(phase in EXPECTED, "packed phase")
    guard(work)
    docs = replay.fixture()
    audit = phase == "check"
    order = tuple(range(len(PAIRS)))
    workers = [(-1, 0, (9,))] if audit else []
    for k, arm in enumerate(order if audit else order + order[::-1]):
        indices = tuple(range(10)) if audit else SHORT if k < len(order) else SHORT[::-1]
        workers.append((k, arm, indices))

    def series(exercise):
        anchors, plans = {}, {}
        for worker, arm, indices in workers:
            exercise(
                live.packed.ORIGINAL, test=run, work=work, docs=docs, worker=worker, arm=arm,
                audit=audit, indices=indices, anchors=anchors, plans=plans,
            )
            if worker >= 0:
                rows = sorted([i, prime, a[1], s.BYTE(a[0])] for (i, prime), a in anchors.items())
                check(s.BYTE(json.dumps(rows).encode()) == EXPECTED[phase], "historical PP outputs")
        check(len(plans) == (10 if audit else 4), "all packed lengths")
        print("exact packed", phase, len(workers), len(anchors), EXPECTED[phase], flush=True)

    live.main(series)
    guard(work)


if __name__ == "__main__":

    def timeout(*_):
        raise TimeoutError("packed PP deadline")

    os.umask(0o077)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(8100 if os.environ["STRATA_ROW_PACKED_PHASE"] == "check" else 12400)
        main()
        signal.alarm(0)
