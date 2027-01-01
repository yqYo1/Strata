"""Localize a GEN 1 vs GEN 4 prefix disagreement without scoring a cohort."""

import fcntl
import math
import re
import signal
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_probe as proof
from front_probe import ROOT, LOCK, check, live, replay, s, unit

SUBSET = (0, 11, 22, 3, 15, 9)
# Locators from the interrupted first-row screen. Neither side is a reference.
PREVIOUS = {
    1: (("fb02ccc32b74162f", "e146fbb43b587f63"),
        ("f624e61d2a90fa13", "6abe593971555d6d"),
        ("4d1f7e49b52cd307", "38e880fcd33bef52"),
        ("8c2b239e303f54d8", "9f4e67d84e26d227"),
        ("b5b9d312053b538d", "4da76afadb4146c8"),
        ("8a868f988f5fc714", "fc5f2a93f74d3abd")),
    4: (("91c816469f9dbbf6", "2225946bc69c5941"),
        ("c18cf1c6bc0aac3c", "ff946ec599fa385a"),
        ("7f71e1c7783fd60b", "bd1dc65e476f0716"),
        ("45b6649612852e18", "1c135292a60f1c9f"),
        ("8d72d009a0737d1a", "de0f395d00f6e5b6"),
        ("3d5d9b2a4bc4b8be", "89e5d110155d6aec")),
}


def guard(full=False):
    path = str(Path(__file__).resolve().relative_to(ROOT))
    check(Path(__file__).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard(full=full)


def host_rows(path, start, tail, steps):
    check(path.is_file() and not path.is_symlink() and start < path.stat().st_size < 2**21, "host log")
    with path.open("rb") as f:
        f.seek(start)
        rows = [line.split() for line in f]
    widths = [min(8, tail - j) for j in range(0, tail, 8)] + [w[2] for w in steps]
    check(len(rows) == 40*len(widths) and
          all(len(v) == 7 and int(v[1]) == i % 40 and int(v[2]) == widths[i // 40]
              and all(re.fullmatch(rb"[0-9a-f]{16}", word) for word in v[3:])
              for i, v in enumerate(rows)), ("host coverage", widths, len(rows)))
    # Include every verified prompt chunk and the T=1 target. The
    # final ymiss includes unused locations and is diagnostic only.
    return [v[3:] for v in rows[:40 * (len(widths) - len(steps) + 1)]]


def differences(x, y, kind):
    check(len(x) == len(y), "trace extent")
    changed = [i for i, pair in enumerate(zip(x, y, strict=True)) if pair[0] != pair[1]]
    if changed:
        k = changed[0]
        print("first change", kind, replay.GDN[k] if kind == "GDN" else divmod(k, 40),
              x[k], y[k], "count", len(changed), flush=True)
    return bool(changed)


def one(_, unused, overlay, *, docs, trace, count, upload=2, repeat=0, planes=7, check_copy=False):
    guard()
    check(overlay == live.packed.ORIGINAL, "original row-v1")
    print("localize", count, int(trace), flush=True)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "layers"

        def setup(args, child):
            proof.setup(args, child, trace)
            check(child["STRATA_ROW_PP_BCS"] == "2" and upload in (0, 1, 2) and repeat in (0, 2),
                  "short PP transfer")
            child["STRATA_ROW_PP_BCS"] = str(upload)
            check("STRATA_LAYER_HASH_FILE" not in child and child["STRATA_STATE_HASH_GDN"] == "1"
                  and child["STRATA_DOORBELL_CHECK"] == "1", "diagnostics")
            if trace:
                child["STRATA_LAYER_HASH_FILE"] = str(path)

        main, primers = [], []
        with s.connect(proof.work(), 1, configure=setup, planes=planes, check_copy=check_copy) as ctx:
            for idx in SUBSET + (22, 3) * repeat:
                i = SUBSET.index(idx)
                c = docs[idx]
                ids, start = c["ids"], c["resume"]
                n = c["span"]
                end = start + n
                if start:
                    primers.append(s.step(ctx, ids[:start], [42], 0, [(0, start-1, "verify")]))
                before = path.stat().st_size if path.exists() else 0
                routes, gdn = [], []

                def inspect(frame, profile, reads):
                    s.dispatch(frame, profile, reads, upload=upload, planes=planes)
                    copies = re.findall(rb"^ROWCOPY checked=(\d+)$", frame, re.M)
                    check(frame.count(b"ROWCOPY ") == len(copies) and
                          list(map(int, copies)) == ([profile.total] if check_copy else []), "copy audit")
                    routes.extend(proof.inspect(frame, start, n, trace))
                    proof.audit_fields(frame)
                    (tags,) = re.findall(rb"^strata prefill: GDN_HASH ([a-f0-9 ]+)$", frame, re.M)
                    gdn.extend(tags.split())
                    check(len(gdn) == 30 and all(len(h) == 4 for h in gdn), "PP state")
                    check(live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
                          == [(5, n, 10*n, 10*n)], "QSA coverage")

                row = s.step(ctx, ids, c["labels"][:count], start,
                             [(start, end, "layer"), (end, len(ids)-1, "verify")], validate=inspect)
                check(row[2][0] == (len(ids)-1, 0, 1, 0, 1) and
                      all(map(math.isfinite, memoryview(row[0]).cast("f"))), "first window")
                layers = host_rows(path, before, len(ids)-1-end, row[2]) if trace else []
                identity = row[3][0]
                print("record", idx, n, *identity, row[1][:16], s.BYTE(row[0])[:16],
                      PREVIOUS[count][i] == (row[1][:16], s.BYTE(row[0])[:16]),
                      b" ".join(gdn).decode(), flush=True)
                main.append((row, gdn, routes, layers))
    guard()
    return main, primers


def main():
    guard(True)
    docs = replay.fixture()

    def runs(exercise):
        results = {}
        for count, trace in ((1, False), (4, False), (4, True), (1, True)):
            results[count, trace] = exercise(live.packed.ORIGINAL, test=one, docs=docs,
                                             count=count, trace=trace)
        failed = 0
        check(all(len(records) == len(SUBSET) and len(primers) == 4
                  for records, primers in results.values()), "coverage")
        for left, right in [((1, t), (4, t)) for t in (False, True)] + [
                ((n, False), (n, True)) for n in (1, 4)]:
            a, primer_a = results[left]
            b, primer_b = results[right]
            s.repeat(primer_a, primer_b)
            for idx, x, y in zip(SUBSET, a, b, strict=True):
                u, v = x[0], y[0]
                check(u[3][0][:3] == v[3][0][:3], "absolute alignment")
                eq = u[0][:s.STRIDE] == v[0][:s.STRIDE]
                check(eq == (u[3][0] == v[3][0]), "identity and bytes")
                same = left[0] != right[0] or u == v
                print("comparison", idx, left, right, eq, same, flush=True)
                bad = differences(x[1], y[1], "GDN")
                if left[1] and right[1]:
                    bad |= differences(x[2], y[2], "routes")
                    bad |= differences([r[1] for r in x[3]], [r[1] for r in y[3]], "verifier IDs")
                    # The activation may be omitted on all hits. The weight
                    # and output buffers can contain unused positions.
                    differences([r[0] for r in x[3]], [r[0] for r in y[3]], "activation")
                    differences([r[3] for r in x[3]], [r[3] for r in y[3]], "miss scratch")
                if not eq or not same:
                    for j in range(min(left[0], right[0])):
                        print("delta", idx, j, replay.distance(u[0], v[0], j),
                              replay.outcome(u[0], j), replay.outcome(v[0], j), flush=True)
                failed += int(bad or not eq or not same)
        print("compared", 24, "differences", failed, flush=True)
        check(not failed, "prefix disagreement")

    live.main(runs)
    guard(True)
    print("first-row diagnostics complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("short PP localization")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(3000)
        main()
        signal.alarm(0)
