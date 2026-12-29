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

REVISION = "b32a6091caf360226fc61b9533e829d2c8ca4fe1"
PRODUCTS = {
    "generate.cpp": [1035335, "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"],
    "generate.o": [2423696, "50db5b7b1dbf3031d969b8a60bc20df309035b027c6c7c29d316df4fb099c0f7"],
    "late_prefill.hpp": [21685, "bca7c9f056961be196746ec0282d043492137db220e2c2ef815c4fc627dd28b0"],
    "strata": [168163040, "979c6ead245eebf44f2643ead44cd328e95e19c1826a9dc5420a7bc34c21e6b3"],
    "sweep.cpp": [22460, "92e42e5b96e9c535753f072020651ef7be942e37156afcd5aa40d67432efe1e1"],
    "sweep.o": [908016, "44b0bb3d7bc545b121da19f892086c60b48c9f562d41a70b93f7a62784ca2d44"],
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


def oracle(frame, idx, n, negative):
    def records(key):
        return [r.split() for r in re.findall(rb"^ROW" + key + rb" (.+)$", frame, re.M)]

    faults, changed = records(b"FAULT"), records(b"BOUNDARY")
    witnesses, stages, sources = records(b"ORACLE"), records(b"STAGE"), records(b"SOURCE")
    if any((faults, changed, witnesses, stages, sources)):
        for line in frame.splitlines():
            if line.startswith((b"ROWFAULT ", b"ROWBOUNDARY ", b"ROWORACLE ", b"ROWSTAGE ", b"ROWSOURCE ")):
                print(line.decode(), flush=True)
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
            control = tuple(w[1:])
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
    if negative and not primer:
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
