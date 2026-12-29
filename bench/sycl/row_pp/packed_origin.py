"""Compare retained prefill and accepted-state signatures after the packed PP stop."""

import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import packed_trial as pilot
from packed_trial import base, check, live, replay, s

COMMON = ["ac051a3b452afb14f8af3bbd4a8b9d88184f61c5b6f7f27483664068f645b46c","42e33e41c9476d3011e6a5089df95eb596240ffe08f8ade887afeeb05161e049"]
STOP = ["e4783e01af9f95bd5ca4c3a04254922312996e22d006effe64abe0402415997e","b48178af3054dcfeb0a8239e65792b4540e9a11f0ac526f1ab699713582a431d"]
PRE = "a0d7 d4ac 85c6 2398 9feb ea9e 389d 81bb 58f5 fafd d3db e0ef 0778 7943 1173 bb46 a583 94f1 966a 7f9e a68e c518 e4f9 6e96 ffa2 7af3 39b8 f93e f300 397a".split()
POST = "a1f4 19d0 f242 ece4 1f9e f133 c931 ebf1 c61f f418 c0d7 6dc8 a7ac 7d86 aa18 230d 7bd5 626e 4dd0 a8e4 8e5f c821 faf2 da3f 0972 06c2 4c1b 3bf2 35a8 98d0".split()
ORDER = ((5, False), (0, False), (0, True), (5, True))
CASES = pilot.SHORT + (0, 1) * 7


def guard(work):
    name = str(HERE.relative_to(s.ROOT))
    check(HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + name), name)
    check("STRATA_ROW_PACKED_PHASE" not in os.environ, "diagnostic phase")
    pilot.guard(work)


def run(_, unused, overlay, *, work, docs, worker, arm, audit, common, baseline):
    guard(work)
    check(overlay == live.packed.ORIGINAL, "original row")
    print("process", worker, arm, audit, flush=True)
    summary = [0, 0, 0, 0]
    local = {}
    with s.connect(work, 3, packed=(arm, audit)) as context:
        for seq, idx in enumerate(CASES):
            c = docs[idx]
            for prime in [True, False] if c["resume"] else [False]:
                slot, before = [], []

                def capture(frame, clocks, evidence):
                    pilot.capture(frame, clocks, evidence, n=0 if prime else c["span"], arm=arm,
                                  audit=audit, slot=slot)
                    matches = re.findall(rb"^strata prefill: GDN_HASH (.+)$", frame, re.M)
                    check(len(matches) == int(not prime), "GDN route")
                    if not prime:
                        before.extend(matches[0].decode().split())
                        check(len(before) == 30, "GDN fingerprint")

                print("entry", worker, seq, idx, int(prime), flush=True)
                value, plan, faults = base.visit(context, c, idx, primer=prime, trace=audit, hook=capture)
                after = [value[4][i] for i in replay.GDN]
                key = (idx, prime)
                # Retain each shape and both early and late commitments even
                # where the original run stopped before its work comparison.
                layout = (plan, slot[0][0]) if not prime else None
                signature = [value[1], s.BYTE(value[0])]
                if not prime:
                    print("layout", worker, seq, idx, *plan, *layout[1], *slot[0][1], flush=True)
                if idx == 1:
                    check(not prime and len(before) == len(after) == len(PRE) == len(POST) == 30,
                          "fingerprint lengths")
                    code = 0 if signature == COMMON else 1 if signature == STOP else 2
                    summary[code] += 1
                    prior = [l for l, x, y in zip(replay.GDN, PRE, before, strict=True) if x != y]
                    final = [l for l, x, y in zip(replay.GDN, POST, after, strict=True) if x != y]
                    print("history", worker, seq, code, prior, final, flush=True)
                    if seq == 1 or code != 0:
                        print("fingerprints", worker, seq, "pp", *before, "accepted", *after, flush=True)
                local.setdefault(key, signature)
                raw = value[:5] + ([], ())
                fixed, early, prior_layout = common.setdefault(key, (raw, before, layout))
                matches = base.compare(fixed, raw, (worker, seq, key))
                if audit:
                    original = baseline.setdefault(key, value)
                    matches = base.compare(original, value, ("replay", worker, seq, key)) and matches
                if faults or not matches or early != before or prior_layout != layout:
                    moved = [l for l, x, y in zip(replay.GDN, early, before) if x != y]
                    print("change", worker, seq, idx, int(prime), moved, prior_layout, layout, faults, flush=True)
                    summary[3] += 1
    rows = sorted([i, prime, *a] for (i, prime), a in local.items())
    history = s.BYTE(json.dumps(rows).encode())
    check(len(rows) == 6 and sum(summary[:3]) == 8, "incomplete signatures")
    guard(work)
    print("finished", worker, *summary, history, int(history == pilot.EXPECTED["time"]), flush=True)


def main():
    work = Path(os.environ["STRATA_ROW_REPLAY"]).resolve(strict=True)
    guard(work)
    docs = replay.fixture()

    def series(exercise):
        common, baseline = {}, {}
        for worker, (arm, audit) in enumerate(ORDER):
            exercise(live.packed.ORIGINAL, test=run, work=work, docs=docs, worker=worker,
                     arm=arm, audit=audit, common=common, baseline=baseline)
        check(len(baseline) == len(common) == 6, "comparison coverage")

    live.main(series)
    guard(work)
    print("observation complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("PP observation deadline")

    os.umask(0o077)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(6000)
        main()
        signal.alarm(0)
