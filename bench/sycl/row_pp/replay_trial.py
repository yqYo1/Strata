"""Check competing operands for the historical layer 39 discrepancy."""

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

REVISION = "154bb0cf94b37f7d45779085d8a9d1a9a6947a36"
PRODUCTS = {
    "generate.cpp": [
        1035335,
        "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"
    ],
    "generate.o": [
        2423696,
        "c916ee153c90732bfe930cf3c04d1bfd7fc713976f9810c2af24d7471cabdf0b"
    ],
    "late_prefill.hpp": [
        30090,
        "272b7c9180ed11b072a3749cb60be811a3d3b13dd00a06710f17e250be10f0ad"
    ],
    "strata": [
        168179424,
        "d481498ef8efe73ac04b742d8a09b9ee652433d82835f5c00b9ccafb8c81657e"
    ],
    "sweep.cpp": [
        22460,
        "92e42e5b96e9c535753f072020651ef7be942e37156afcd5aa40d67432efe1e1"
    ],
    "sweep.o": [
        925376,
        "f48f23dfc827b4953d016bbae5b8e2de754168cca33ac29a02c8617a23d31550"
    ]
}
ORDER = (3,)
CASES = (9,)


def guard(work):
    replay.validate(None)
    check(
        HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + str(HERE.relative_to(s.ROOT))),
        "replay controller",
    )
    build.identity(work, REVISION, PRODUCTS)


def oracle(frame, idx, n, negative):
    def records(key):
        return [r.split() for r in re.findall(rb"^ROW" + key + rb" (.+)$", frame, re.M)]

    faults, changed = records(b"FAULT"), records(b"BOUNDARY")
    witnesses, stages, sources = records(b"ORACLE"), records(b"STAGE"), records(b"SOURCE")
    if any((faults, changed, witnesses, stages, sources)):
        for line in frame.splitlines():
            if line.startswith((b"ROWFAULT ", b"ROWBOUNDARY ", b"ROWORACLE ", b"ROWSTAGE ", b"ROWSOURCE ")):
                print(line.decode(), flush=True)
    signature = [(b"PLANEPART", records(b"PLANEPART")), (b"SCAN", records(b"SCAN"))]
    for key, items in signature:
        for fields in items:
            print("ROW" + key.decode(), b" ".join(fields).decode(), flush=True)
    if not n:
        check(all(not a for _, a in signature), "no search on primer")
    else:
        check(idx == 9 and n == 2048, "fixed diagnostic")
        (plane,) = signature[0][1]
        slot, gate, up, gl, gh, ul, uh = map(int, plane)
        check(0 <= slot < 8 and 0 <= gate < up < 256, "previous users")
        check((gl + 256 * gh, ul + 256 * uh) == (34885, -11247), "control dots")
        scans = signature[1][1]
        budget = [4096 * 2080, 4096] + [512 * 2080] * 5 + [2080] * 5
        for j, (row, count) in enumerate(zip(scans, budget, strict=True)):
            kind, total, g, u, matches, source, lo, hi = map(int, row)
            check(kind == j and total == count and 0 <= matches <= min(g, u) <= max(g, u) <= total, "coverage")
            if matches:
                check(0 <= lo < hi <= 64 and source >= 0, "first interval")
            else:
                check((source, lo, hi) == (-1, -1, -1), "no interval")
    failures = []
    if changed:
        failures.append("input or final accumulation")
    expected = [int(f[0]) for f in faults]
    if (idx == 9 and n) or any(v[0] == b"40" for v in witnesses):
        expected.append(40)
    check(n or not expected, "probe on primer")
    check([int(v[0]) for v in witnesses] == expected, "CPU witness coverage")
    check([int(v[0]) for v in sources] == expected, "weight location coverage")
    check(
        [(int(v[0]), int(v[1])) for v in stages] == [(slot, j) for slot in expected for j in (0, 1)],
        "missing GPU stage evidence",
    )
    control = ()
    for i, (w, loc) in enumerate(zip(witnesses, sources, strict=True)):
        check(
            len(w) == 17
            and len(loc) == 2
            and -1 <= int(loc[1]) < 256
            and all(re.fullmatch(rb"[0-9a-f]{8}", h) for h in w[9:10] + w[11:])
            and re.fullmatch(rb"[0-9a-f]{4}", w[10]),
            "oracle format",
        )
        slot, row, token, expert, diff = map(int, w[:5])
        check(0 <= row < n * 8 and 0 <= token < n and 0 <= expert < 256, "sample range")
        if slot == 40:
            check((token, expert) == (519, 1), "fixed control")
            if idx == 9 and (row, w[9], w[10]) != (64, b"3e80c018", b"372d"):
                failures.append("reference changed")
            control = (tuple(w[1:]), signature)
        else:
            f = faults[i]
            check(w[1:4] == [f[1], f[3], f[4]] and f[8] == w[9], "witness metadata")
        if diff != (0 if slot == 40 or not i else -1) or any(map(int, w[5:9])):
            failures.append(("weight or token bank", slot))
        for v in stages[2 * i : 2 * i + 2]:
            check(len(v) == 23 and all(re.fullmatch(rb"[0-9a-f]{8}", h) for h in v[13:]), "stages")
            if (
                any(map(int, v[2:13]))
                or w[13:17] != v[13:15] + v[21:23]
                or len(set(v[15:18])) != 1
                or len(set(v[18:21])) != 1
            ):
                failures.append(("stage differences", slot, int(v[1])))
    if faults and not negative:
        failures.append("live replay discrepancy")
    return failures, control


def inspect(frame, n, negative):
    stats = [l.split() for l in re.findall(rb"^ROWREPLAY (.*)$", frame, re.M)]
    faults = [l.split() for l in re.findall(rb"^ROWFAULT (.*)$", frame, re.M)]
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
    if not negative:
        return evidence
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
        n = 0 if primer else c["span"]
        observed["errors"], observed["control"] = oracle(frame, idx, n, negative)
        observed["replay"] = inspect(frame, n, negative)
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
    if not primer:
        check((state, score) == replay.KNOWN[1], "reference document label outputs")
    if observed["errors"]:
        print("fault state", state, score, windows, observed["errors"], flush=True)
    record = (raw, state, windows, keys, observed["fields"], observed["replay"], observed["control"])
    return record, observed.get("plan"), observed["errors"]


def compare(ref, current, label):
    a, committed, wins, keys, fields, before, left = ref
    raw, state, windows, actual, meta, after, right = current
    check(fields.keys() == meta.keys() and [k[:3] for k in keys] == [k[:3] for k in actual], "alignment")
    same = (committed == state, wins == windows, a == raw, before == after, left == right)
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
                current, plan, faults = visit(context, c, idx, primer=prime, negative=negative)
                if plan:
                    key = (arm, idx)
                    if key not in plans:
                        print("allocation", *key, *plan, flush=True)
                    check(plans.setdefault(key, plan) == plan, "loan and transfer equality")
                key = (idx, prime)
                if key not in anchors:
                    print("first", worker, key, current[1], s.BYTE(current[0]), flush=True)
                ref = anchors.setdefault(key, current)
                matches = compare(ref, current, (worker, seq, key))
                check(matches and not faults, ("PP repeat or oracle discrepancy", faults))
    guard(work)
    print("finished", worker, flush=True)


def main():
    work = Path(os.environ["STRATA_ROW_REPLAY"]).resolve(strict=True)
    guard(work)
    docs = replay.fixture()
    check(
        CASES == (9,) and ORDER == (3,) and docs[9]["resume"] and docs[9]["span"] == 2048,
        "coverage",
    )

    def series(exercise):
        anchors, plans = {}, {}
        for k in range(-1, len(ORDER)):
            exercise(
                live.packed.ORIGINAL, test=run, work=work, docs=docs, worker=k, anchors=anchors, plans=plans
            )
        check(set(anchors) == {(9, True), (9, False)}, "primer and active key")
        check(plans == {(3, 9): (1234, 2018, 2018, 1489338368, 1488784384, 2, 40, 17852522496)}, "placement")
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
        signal.alarm(3600)
        main()
        signal.alarm(0)
