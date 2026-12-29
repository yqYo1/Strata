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

REVISION = "82f6552b2b87ee30d6f68fdf3715eae4339338ea"
PRODUCTS = {
    "generate.cpp": [
        1035335,
        "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501"
    ],
    "generate.o": [
        2423696,
        "e849d8a491f14a6dcf118617c62b3db6d76592388757c77ad55273d58abf308a"
    ],
    "late_prefill.hpp": [
        40462,
        "24f6918596c5329c028b64bdf5ad1ab4b86e4b92894f7d780e31703b379a0336"
    ],
    "strata": [
        168268400,
        "12a2149aaead14e2bb5c60d8cf9b4a63aa5b25b83043f97662df75c0ded0eedb"
    ],
    "sweep.cpp": [
        29097,
        "7af9f3bb06e59e14d6bb5f7260a745f2f82db46263ff018fde25100aee674a45"
    ],
    "sweep.o": [
        1000392,
        "821782b0f5d6b00786b32c9b0963f5bed1ae6a020da323a1206a86c66a013edc"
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
    signature = [(k, records(k)) for k in (b"PLANEPART", b"SCAN", b"IMAGE", b"CHAIN", b"PREFIXES", b"PRIOR", b"DEVICE")]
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
        check((slot, gate, up) == (1, 244, 245), "fixed physical slots")
        check(tuple(map(int, scans[7])) == (7, 2080, 1, 1, 1, 1, 0, 64), "previous Down match")
        check(sum(int(row[4]) for row in scans) == 1, "alternative joint match")
        for j, (image, control) in enumerate(zip(signature[2][1], (
            (b"3e4abae0", b"3f06ca05", b"4df33022"),
            (b"bd78855e", b"401ebf89", b"3d5fdf31"),
        ), strict=True)):
            role, changed_columns, fresh, prior, digest, stale_digest = image
            check(int(role) == j and 0 < int(changed_columns) <= 512, "GU rows")
            check((fresh, prior, digest) == control and re.fullmatch(rb"[\da-f]{8}", stale_digest), "GU bits")
        steps = outputs = joint = 0
        samples = {}
        corners = {(0, 0), (32, 0), (0, 32), (32, 32)}
        for g, u, step, y, fingerprint in signature[3][1]:
            pair = (int(g), int(u))
            check(pair not in samples and all(0 <= i <= 32 for i in pair), "duplicate strip pair")
            for token in (step, y, fingerprint):
                check(re.fullmatch(rb"[\da-f]{8}", token), "chain word")
            has_step = step == b"380f055d"
            has_y = y == b"400fd0f0"
            check(has_step or has_y or pair in corners, "unplanned strip pair")
            steps += has_step
            outputs += has_y
            joint += int(all(pair) and has_step and has_y)
            samples[pair] = step, y
        check(corners <= samples.keys() and samples[0, 0] == (b"37170649", b"3f834d2b"), "clean Down")
        (counts,) = signature[4][1]
        check(tuple(map(int, counts)) == (1089, steps, outputs, joint), "strip census")
        (prior,) = signature[5][1]
        groups, rows, panels, start, end, padded, size = map(int, prior)
        check(groups == 16 and 64 < rows <= 8192 and 0 <= start <= 64 < end <= rows
              and panels * 8 >= rows and 0 <= padded < panels * 8 and 0 < panels <= 1088
              and size == 4194304, "captured Down slots")
        check((steps, outputs, joint) == (1, 1, 1), "unique corner")
        # Compare device words against the prior process, not just the
        # concurrently reconstructed CPU fixture.
        corners = (
            (b"3e4abae0", b"bd78855e", b"37170649", b"3f834d2b", b"b7bb46e4"),
            (b"3f06ca05", b"bd78855e", b"379a83b9", b"bdf5b8be", b"44a0b5d5"),
            (b"3e4abae0", b"401ebf89", b"380119a0", b"c0280a0f", b"44081aea"),
            (b"3f06ca05", b"401ebf89", b"380f055d", b"400fd0f0", b"d25b3736"),
        )
        for mask, (level, *words) in zip((0, 1, 2, 3, 0), signature[6][1], strict=True):
            check(int(level) == mask and tuple(words) == corners[mask], "device intervention")
        print("downstream matches", steps, outputs, joint, flush=True)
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
