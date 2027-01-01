"""Compare short continuations with PP copies on the in-order compute queue."""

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


PILOT = (0, 11, 22, 3, 15, 9)
# Reproducibility anchors from the preceding direct and expansion
# comparisons, separate from the BF16 and GGUF quality references.
FIRST = (
    "e146fbb43b587f63bf4554c26c1b8bfc89d28b88d203f2362204cabe66bee3a1",
    "6abe593971555d6d5f5faffde4d9b913be6c9cedc2784f01dc981d3af0c29cba",
    "38e880fcd33bef521f308c6e1561a97616f0c97c26d8365276eaf000030ee1f2",
    "915e526e16be71b52223ff2f7be34be9f19f96668bbf89398baf0c06ad1cb3a7",
    "4da76afadb4146c88181f35a77f34880a18421039d58b00904d409eae62d6e99",
    "fc5f2a93f74d3abd9761a62974c1909d6c9be6ec1769679e40c212b43d7e5032",
)


def guard(full=False):
    proof.guard(full=full)
    for path in (Path(__file__).resolve(), HERE / "suffix_experts.py"):
        key = str(path.relative_to(ROOT))
        check(path.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + key), key)


def run(_, unused, overlay, *, mode, docs, count=4):
    guard()
    check(overlay == live.packed.ORIGINAL, "row-v1")
    records, routes, primers = [], [], []

    def setup(args, child):
        proof.setup(args, child, False)
        check(child["STRATA_ROW_PP_BCS"] == "2", "initial weight copy mode")
        child["STRATA_ROW_PP_BCS"] = "0"

    def inspect(frame, profile, reads):
        s.dispatch(frame, profile, reads, upload=0)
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
            first = records[-1][3][0]
            print("prefix", mode, len(records) - 1, *first, flush=True)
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
        subset = [docs[i] for i in PILOT]
        pilots = {}
        for mode in (1, 0):
            one, routes, primers = collect(mode, subset, 1)
            four, routes4, primers4 = collect(mode, subset)
            check(routes == routes4, "first-row paths")
            s.repeat(primers, primers4)
            for i, a, b, expected in zip(PILOT, one, four, FIRST, strict=True):
                check(a[0] == b[0][:s.STRIDE] and a[3] == b[3][:1], ("first-row identity", mode, i))
                if mode:
                    check(a[3][0][3] == expected, ("copy schedule mismatch", i))
            pilots[mode] = four
        print("first row complete", flush=True)
        records, actual, prefix = {}, {}, {}
        for mode in (1, 0, 0, 1):
            observed, spans, primers = collect(mode, docs)
            check(len(primers) == 10, "cache primers")
            for i, head in zip(PILOT, pilots[mode], strict=True):
                row = observed[i]
                if row[2] != head[2]:
                    print("pilot schedule", mode, i, head[2], row[2], flush=True)
                check(row[:2] == head[:2] and row[3] == head[3], ("main vs pilot", mode, i))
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
