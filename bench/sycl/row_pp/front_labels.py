"""Compare full-vocabulary short PP continuations on both fitted worker routes."""

import fcntl
import json
import re
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_probe as proof
from front_probe import LOCK, ROOT, check, live, replay, s, unit


def guard(full=False):
    proof.guard(full=full)
    path = str(Path(__file__).resolve().relative_to(ROOT))
    check(Path(__file__).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)


def run(_, unused, overlay, *, mode, docs, count=4):
    guard()
    check(overlay == live.packed.ORIGINAL, "row-v1")
    records, routes, primers = [], [], []

    def setup(args, child):
        proof.setup(args, child, False)

    def inspect(frame, profile, reads):
        s.dispatch(frame, profile, reads)
        proof.audit_fields(frame)
        spans = [(int(a), int(b), p.decode())
                 for a, b, p in re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$", frame, re.M)]
        check(spans == reads and frame.count(b"ROWREAD ") == len(reads), "all PP reads")
        layers = [(a, b) for a, b, kind in spans if kind == "layer"]
        start, n = (layers[0][0], layers[0][1] - layers[0][0]) if layers else (0, 0)
        proof.inspect(frame, start, n, False)
        qsa = live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
        check(qsa == ([(5, n, 10 * n, 10 * n)] if layers else []), ("QSA rows", qsa))
        if len(reads) == 2:
            (report,) = re.findall(s.PP, frame, re.M)
            routes.append([spans, int(report[0]), int(report[5])])
            print("measured", mode, len(records), *routes[-1], flush=True)

    with s.connect(proof.work(), mode, configure=setup) as context:
        for c in docs:
            ids, start = c["ids"], c["resume"]
            end = start + c["span"]
            if start:
                primers.append(s.step(context, ids[:start], [42], 0, [(0, start - 1, "verify")],
                                      validate=inspect))
            reads = [(start, end, "layer" if mode else "verify"), (end, len(ids) - 1, "verify")]
            records.append(s.step(context, ids, c["labels"][:count], start, reads, validate=inspect))
    check(len(records) == len(routes) == len(docs), "route coverage")
    guard()
    return records, routes, primers


def main():
    guard(True)
    docs = replay.fixture()
    wire = json.dumps(docs, sort_keys=True, separators=(",", ":")).encode()
    check(s.BYTE(wire) == s.WIRE and all(len(c["ids"]) <= 2304 for c in docs), "corpus")

    def sessions(exercise):
        def collect(mode, batch, count=4):
            return exercise(live.packed.ORIGINAL, test=run, mode=mode, docs=batch, count=count)

        # A longer forced continuation must not alter the first row.
        subset = [docs[i] for i in (0, 11, 22, 3, 15, 9)]
        for mode in (1, 0):
            one, routes, primers = collect(mode, subset, 1)
            four, routes4, primers4 = collect(mode, subset)
            check(routes == routes4, "first-row paths")
            s.repeat(primers, primers4)
            for a, b in zip(one, four, strict=True):
                check(a[0] == b[0][:s.STRIDE] and a[3] == b[3][:1], "first-row identity")
        print("first row complete", flush=True)
        records, actual, prefix = {}, {}, {}
        for mode in (1, 0, 0, 1):
            observed, spans, primers = collect(mode, docs)
            check(len(primers) == 10, "cache primers")
            if mode in records:
                check(spans == actual[mode], "different launch sequence")
                s.repeat(records[mode], observed)
                s.repeat(prefix[mode], primers)
            else:
                records[mode], actual[mode], prefix[mode] = observed, spans, primers
        guard()
        s.score(wire, records, route_evidence=actual)

    live.main(sessions)
    guard(True)
    print("front labels complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("short PP scoring")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(22400)
        main()
        signal.alarm(0)
