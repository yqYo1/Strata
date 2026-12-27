"""Localize the failed short-PP repeat without running the quality screen again."""

import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import suffix_trial as s

GDN = [i for i in range(40) if i % 4 != 3]
TARGET = 9
KNOWN = (
    (
        "c7c03faea9a5d66fcccb5b5dacc02815291f7eb5631724f693d6baae6a1d894a",
        "cb018e610103aa33e36b65d18b9d35171c6c444dbc96edb2dace0dd434df307b",
    ),
    (
        "3d5d9b2a4bc4b8be5ee5d7e730dcf17022afe7ea5796d91cbabf3c83552af2ea",
        "89e5d110155d6aecd96989c95942ef5ecbea1dc788d550ed10f211acb909d5aa",
    ),
)


def validate(work):
    s.verify(work)
    name = str(HERE.relative_to(s.ROOT))
    s.check(HERE.read_bytes() == s.git(s.ROOT, "show", sys.argv[1] + ":" + name), name)


def fixture():
    from observe import PACK

    s.git(s.ROOT, "merge-base", "--is-ancestor", s.fixture.SOURCE, sys.argv[1])
    ready = s.live.assets(check_only=True)[0]
    s.check(ready == PACK / "ready.json", "pack index")
    expected = json.loads(ready.read_bytes())["sha256"]
    for filename in ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json"):
        rel = "pack/tokenizer/" + filename
        s.check(s.digest(PACK / rel) == expected[rel], rel)
    _, tok = s.regular(True)
    wire = s.fixture.cases(tok, lambda spec: s.git(s.ROOT, "show", spec), s.check)
    s.check(s.BYTE(wire) == s.WIRE and len(wire) == 202505, "wire")
    docs = json.loads(wire)
    c = docs[TARGET]
    s.check(
        (c["path"], c["resume"], c["span"], len(c["ids"])) == ("serve/test_structured.py", 12, 2048, 2076),
        "diagnostic shape",
    )
    return docs


def outcome(data, j):
    x = memoryview(data).cast("f")[j * s.V : (j + 1) * s.V]
    # Cover the complete output projection, including special tokens.
    s.check(len(x) == s.V and all(map(math.isfinite, x)), "nonfinite row")
    best = max(range(s.V), key=x.__getitem__)
    second = max(x[i] for i in range(s.V) if i != best)
    return (best, x[best] - second)


def distance(a, b, j):
    al = memoryview(a).cast("f")[j * s.V : (j + 1) * s.V]
    bl = memoryview(b).cast("f")[j * s.V : (j + 1) * s.V]
    abits, bbits = (v.cast("B").cast("I") for v in (al, bl))
    n = sum(x != y for x, y in zip(abits, bbits, strict=True))
    first = next((k for k in range(s.V) if abits[k] != bbits[k]), None)
    delta = [abs(x - y) for x, y in zip(al, bl, strict=True)]
    return [n, first, max(delta), math.sqrt(math.fsum(t * t for t in delta) / s.V)]


def inspect(context, c, i, turn, anchors, *, prime=False):
    meta = {}

    def capture(frame, profile, reads):
        s.dispatch(frame, profile, reads)
        (state,) = re.findall(rb"^strata serve: STATE_HASH L=\d+ (.*)$", frame, re.M)
        (gdn,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
        meta.update(pair.split("=", 1) for pair in state.decode().split())
        meta.update(zip(GDN, gdn.decode().split(), strict=True))

    ids, base = c["ids"], c["resume"]
    end = base + c["span"]
    if prime:
        ids = ids[:base]
        base = 0
        reads = [(0, len(ids) - 1, "verify")]
    else:
        reads = [(base, end, "layer"), (end, len(ids) - 1, "verify")]
    raw, state, windows, keys = s.step(
        context, ids, [42] if prime else c["labels"], base, reads, validate=capture
    )
    key = (i, prime)
    digest = (state, s.BYTE(raw))
    category = KNOWN.index(digest) if not prime and i == TARGET and digest in KNOWN else -1
    if key not in anchors:
        anchors[key] = (raw, state, windows, keys, meta)
        print("anchor", turn, key, category, [outcome(raw, j) for j in range(len(keys))], flush=True)
    a, committed, wins, proof, fields = anchors[key]
    s.check(
        fields.keys() == meta.keys() and [k[:3] for k in proof] == [k[:3] for k in keys], "misalignment"
    )
    changed = [k for k in fields if meta[k] != fields[k]]
    print(
        "compare",
        turn,
        key,
        category,
        int(state == committed),
        int(raw == a),
        int(wins == windows),
        changed,
        flush=True,
    )
    if a != raw:
        for j in range(len(keys)):
            print("delta", turn, key, j, distance(a, raw, j), outcome(a, j), outcome(raw, j), flush=True)
    return category


def run(_, unused, overlay, *, work, docs, worker, anchors):
    validate(work)
    marks = []
    with s.connect(work, 1) as context:
        schedule = [*range(10)] + [8, 9] * 4
        for seq, i in enumerate(schedule):
            print("entry", worker, seq, i, flush=True)
            c = docs[i]
            if c["resume"]:
                inspect(context, c, i, (worker, seq), anchors, prime=True)
            value = inspect(context, c, i, (worker, seq), anchors)
            if i == TARGET:
                marks.append(value)
    validate(work)
    return marks


def main():
    s.check(os.environ["STRATA_SUFFIX_PHASE"] == "replay", "phase")
    work = Path(os.environ["STRATA_ROW_SUFFIX"]).resolve(strict=True)
    validate(work)
    docs = fixture()

    def sessions(exercise):
        anchors = {}
        visits = [
            exercise(s.live.packed.ORIGINAL, test=run, work=work, docs=docs, worker=k, anchors=anchors)
            for k in range(4)
        ]
        s.check(len(anchors) == 14 and all(len(row) == 5 for row in visits), "schedule")
        print("diagnosis only", visits, flush=True)

    s.live.main(sessions)
    validate(work)


if __name__ == "__main__":

    def timeout(*_):
        raise TimeoutError("short PP localization")

    signal.signal(signal.SIGALRM, timeout)
    with s.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(3600)
        main()
        signal.alarm(0)
