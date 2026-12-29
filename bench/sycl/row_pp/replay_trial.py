"""Check immediate PP product replay and then the committed short-segment outputs."""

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

import replay_build as build

REVISION = "aebd223a37b47ab949beebb8362af0f35f50eaed"
PRODUCTS = {
    "generate.cpp": [1035335, "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"],
    "generate.o": [2423696, "754e91e77b7afc32d8709cbed05279718c3b4f01c8126d6abe6dca1f8226d13c"],
    "late_prefill.hpp": [9805, "1de686d1e9082f3c52c41637f323d276d0e8770d5a804cdcabae66b9f297c1f9"],
    "strata": [168066880, "7371b83b3f4a7dd7cbbb7f41264463d29b1452532ebb690ad2b8d42c2c52a284"],
    "sweep.cpp": [22454, "e0acd00a89f08bbf719d7084989de426b573c2a2545670106067407bfe5be43d"],
    "sweep.o": [832856, "303fbb84fcc3f1022a6a5109bc40a23e9355cb621981fed7c1c60c07c535ac5d"],
}
ORDER = (3, 1, 1, 3) * 2
CASES = (*range(10), *([5, 9, 0, 9] * 4))


def guard(work):
    replay.validate(None)
    check(
        HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + str(HERE.relative_to(s.ROOT))),
        "replay controller",
    )
    build.identity(work, REVISION, PRODUCTS)


def inspect(frame, n, negative):
    stats = [l.split() for l in re.findall(rb"^ROWREPLAY (.*)$", frame, re.M)]
    faults = [l.split() for l in re.findall(rb"^ROWFAULT (.*)$", frame, re.M)]
    if faults:
        print("witness", faults, flush=True)
    check(len(stats) == (40 if n else 0), "layer count")
    evidence = []
    for i, line in enumerate(stats):
        l, rows, leaders, visits, groups = map(int, line[:5])
        check(
            l == i and rows == visits == 8 * n and n <= leaders <= visits and 1 <= groups <= 256,
            ("duplicate visits", line),
        )
        check(len(line) == 9 and all(re.fullmatch(rb"[a-f0-9]{8}", v) for v in line[5:]), "fingerprint")
        evidence.append((leaders, groups, *line[5:]))
    should = [(0, 7 * 2048 + 511), (5, 9 * 2048 + 2047), (39, 10 * 2048 + 255)] if n and negative else []
    check([(int(k[0]), int(k[5])) for k in faults] == should, "replay disagreement or missing sentinel")
    for k in faults:
        l, r, within, token, expert = map(int, k[:5])
        check(
            len(k) == 16
            and (int(k[6], 16) ^ int(k[7], 16)) == 1
            and 0 <= token < n
            and 0 <= expert < 256
            and 0 <= within < 8192
            and 0 <= r < 8 * n
            and (r == 8 * n - 1 if l != 39 else within == 0),
            "sentinel coordinates",
        )
    return evidence


def visit(context, c, idx, *, primer=False, negative=False):
    ids, base = c["ids"], c["resume"]
    end = base + c["span"]
    if primer:
        ids = ids[:base]
        base = 0
        reads = [(0, len(ids) - 1, "verify")]
    else:
        reads = [(base, end, "layer"), (end, len(ids) - 1, "verify")]
    observed = {}

    def capture(frame, profile, ranges):
        observed["replay"] = inspect(frame, 0 if primer else c["span"], negative)
        s.dispatch(frame, profile, ranges)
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
            check(layers == [(5, n, 10 * n, 10 * n)], "attention shape")
            (loan,) = live.numbers(
                frame, rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$"
            )
            (upload,) = live.numbers(frame, rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
            observed["plan"] = (*loan, *upload)
            observed["timing"] = tuple(
                sum(sum(map(int, row[i:j])) for row in clocks[:2]) for i, j in ((1, 2), (2, 4))
            )

    raw, state, windows, keys = s.step(
        context, ids, [42] if primer else c["labels"], base, reads, validate=capture
    )
    check(all(map(math.isfinite, memoryview(raw).cast("f"))), "nonfinite logit")
    score = s.BYTE(raw)
    variant = -1
    if not primer and idx == replay.TARGET and (state, score) in replay.KNOWN:
        variant = replay.KNOWN.index((state, score))
    print("observed", idx, int(primer), variant, *observed.get("timing", ()), flush=True)
    return (raw, state, windows, keys, observed["fields"], observed["replay"]), observed.get("plan")


def compare(ref, current, label):
    a, committed, wins, keys, fields, before = ref
    raw, state, windows, actual, meta, after = current
    check(fields.keys() == meta.keys() and [k[:3] for k in keys] == [k[:3] for k in actual], "alignment")
    same = (committed == state, wins == windows, a == raw, before == after)
    if not all(same):
        names = [k for k in fields if meta[k] != fields[k]]
        print("difference", label, same, names, flush=True)
        for l, (u, v) in enumerate(zip(before, after, strict=True)):
            if u != v:
                print("first replay change", l, u, v, flush=True)
                break
        if a != raw:
            for j in range(len(keys)):
                print(
                    "delta",
                    label,
                    j,
                    replay.distance(a, raw, j),
                    replay.outcome(a, j),
                    replay.outcome(raw, j),
                    flush=True,
                )
    return all(same)


def run(_, unused, overlay, *, work, docs, worker, anchors, plans):
    guard(work)
    negative = worker < 0
    arm = 3 if negative else ORDER[worker]
    check(overlay == live.packed.ORIGINAL, "row-v1")
    print("process", worker, arm, flush=True)
    with s.connect(work, arm, replay_sentinel=negative) as context:
        for seq, idx in enumerate([9] if negative else CASES):
            c = docs[idx]
            for prime in [True, False] if c["resume"] else [False]:
                print("entry", worker, seq, idx, int(prime), flush=True)
                current, plan = visit(context, c, idx, primer=prime, negative=negative)
                if plan:
                    key = (arm, idx)
                    if key not in plans:
                        print("allocation", *key, *plan, flush=True)
                    check(plans.setdefault(key, plan) == plan, "loan and transfer equality")
                key = (idx, prime)
                if key not in anchors:
                    print("first", worker, key, current[1], s.BYTE(current[0]), flush=True)
                ref = anchors.setdefault(key, current)
                check(compare(ref, current, (worker, seq, key)), "repeat or cross-loan discrepancy")
    guard(work)
    print("finished", worker, flush=True)


def main():
    work = Path(os.environ["STRATA_ROW_REPLAY"]).resolve(strict=True)
    guard(work)
    docs = replay.fixture()
    check(
        len(CASES) == 26 and CASES.count(9) == 9 and sum(bool(docs[i]["resume"]) for i in CASES) == 16,
        "coverage",
    )

    def series(exercise):
        anchors, plans = {}, {}
        for k in range(-1, len(ORDER)):
            exercise(
                live.packed.ORIGINAL, test=run, work=work, docs=docs, worker=k, anchors=anchors, plans=plans
            )
        check(len(anchors) == 14 and len(plans) == 20, "all shapes")
        for i in range(10):
            small, large = plans[1, i], plans[3, i]
            check(large[0] < small[0] and large[1:3] == small[1:3] and large[4] > small[4], "distinct loan")
        print("exact replay", len(CASES) * len(ORDER), len(anchors), flush=True)

    live.main(series)
    guard(work)


if __name__ == "__main__":

    def timeout(*_):
        raise TimeoutError("PP shadow deadline")

    os.umask(0o077)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(10800)
        main()
        signal.alarm(0)
