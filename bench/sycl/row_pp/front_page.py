"""Check the last partial host KV page and its next live writes in the fitted worker."""

import fcntl
import json
import math
import re
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_probe as proof
from front_probe import LOCK, ROOT, check, live, replay, s, trial, unit

EMPTY = f"{1469598103934665603:016x}"


def guard(full=False):
    path = str(Path(__file__).resolve().relative_to(ROOT))
    check(Path(__file__).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    proof.guard(full=full)


def advance(context, ids, token):
    fields = {}

    def inspect(frame, profile, reads):
        s.dispatch(frame, profile, reads)
        proof.inspect(frame, 0, 0, False)
        proof.audit_fields(frame)
        (state,) = re.findall(rb"^strata serve: STATE_HASH L=\d+ (.*)$", frame, re.M)
        (gdn,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
        fields.update(z.split("=", 1) for z in state.decode().split())
        fields.update(zip(replay.GDN, gdn.decode().split(), strict=True))

    # The last forced ID has not yet entered KV. Verifier T=1 commits
    # that cell. Only the next label is predetermined.
    raw, state, windows, keys = s.step(context, ids, [token], len(ids) - 1, [], validate=inspect)
    check(all(map(math.isfinite, memoryview(raw).cast("f"))), "nonfinite score")
    check(windows == [(len(ids)-1, 0, 1, 0, 1)], ("one cell", windows))
    return raw, state, windows, keys, fields, [], ()


def compare(records, key, record, length):
    check((record[4]["stale"] == EMPTY) == (length % 4 == 0), "page extent")
    reference = records.setdefault(key, record)
    same = trial.compare(reference, record, key)
    changed = sorted((k for k in reference[4] if reference[4][k] != record[4][k]), key=str)
    print("differing fields", *key, length, changed, flush=True)
    check(same and (not changed or (changed == ["stale"] and length % 4)), "page or live state")
    return bool(changed)


def run(_, unused, overlay, *, docs, records, reverse):
    guard()
    check(overlay == live.packed.ORIGINAL, "original overlay")
    print("page run", int(reverse), flush=True)
    changed, rows = [], []
    with s.connect(proof.work(), 1, configure=lambda a, c: proof.setup(a, c, False)) as context:
        for idx in (reversed(range(10)) if reverse else range(10)):
            doc = docs[idx]
            for primer in (True, False) if doc["resume"] else (False,):
                def inspect(frame, clocks, _):
                    proof.inspect(frame, doc["resume"], 0 if primer else doc["span"], False)
                    proof.audit_fields(frame)
                    check(len(clocks) == 5, "phase clocks")

                record, _, faults = trial.visit(context, doc, idx, primer=primer, trace=False, hook=inspect)
                check(not faults, "unexpected replay")
                length = doc["resume"] if primer else len(doc["ids"]) + 3
                if compare(records, (idx, -1 if primer else 0), record, length):
                    changed.append(idx)
                rows.append([idx, primer, record[1], s.BYTE(record[0])])

            ids = doc["ids"] + doc["labels"]
            check(len(ids) == length + 1, "last committed position")
            # Write through the first cell on the next page, including
            # the aligned control, with no intermediate prompt read.
            for j in range(1, (-length) % 4 + 2):
                token = 36 + j
                current = advance(context, ids, token)
                compare(records, (idx, j), current, len(ids))
                ids.append(token)
    seen = s.BYTE(json.dumps(sorted(rows)).encode())
    print("page result", reverse, seen, sorted(changed), flush=True)
    check(seen == proof.EXPECTED, "original short continuations")
    guard()
    return sorted(changed)


def main():
    guard(True)
    docs = replay.fixture()

    def runs(exercise):
        records = {}
        for reverse in (False, True):
            changes = exercise(live.packed.ORIGINAL, test=run, docs=docs,
                               records=records, reverse=reverse)
            check(changes == ([0, 1, 2, 3, 4, 5, 7, 8] if reverse else []), "order evidence")

    live.main(runs)
    guard(True)
    print("partial page writes complete", flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("page test")
    signal.signal(signal.SIGALRM, expire)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(3600)
        main()
        signal.alarm(0)
