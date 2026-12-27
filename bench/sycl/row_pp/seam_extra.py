"""Resolve the four broader diagnostic differences without changing G25 or PP."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seam_probe as p
from seam_probe import LOCK, ROOT, live, s, BYTE, check, git

PARENT = "a86f98a83f7881d3cf43c2f89b92c5b3529ee6a7"
WITNESS = "ac88d20a864e995d36835ea3d1f1d329dd690b3837670d98265a153ef68dcf11"


def validate(work):
    p.validate(work)
    check(
        git(ROOT, "show", sys.argv[1] + ":" + str(Path(__file__).resolve().relative_to(ROOT)))
        == Path(__file__).read_bytes(),
        "controller",
    )
    git(
        ROOT,
        "diff",
        "--exit-code",
        PARENT,
        sys.argv[1],
        "--",
        "bench/sycl/row_pp/seam_probe.py",
        "bench/sycl/row_pp/seam_trial.py",
        "bench/sycl/row_pp/suffix_trial.py",
        "bench/sycl/row_pp/suffix_replay.py",
    )


def measure(_, unused, overlay, *, work):
    check(overlay == live.packed.ORIGINAL, "diagnostic overlay")
    validate(work)
    seen = {}
    witnesses = []
    delta = []
    with s.connect(work, 1) as context:
        for start, pattern in p.KEYS + p.KEYS:
            ids = p.prompt(start, pattern)
            end = start + 2048
            for phase, (prefix, labels, resume, reads) in enumerate(
                (
                    (ids[:start], [42], 0, [(0, start - 1, "verify")]),
                    (ids, p.LABELS, start, [(start, end, "layer"), (end, end + 15, "verify")]),
                )
            ):
                field = {}

                def inspect(frame, profile, spans):
                    s.dispatch(frame, profile, spans)
                    (line,) = re.findall(rb"^strata serve: STATE_HASH L=(.*)$", frame, re.M)
                    (gdn,) = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", frame, re.M)
                    length, items = line.split(maxsplit=1)
                    field.update(pair.split("=", 1) for pair in items.decode().split())
                    check(
                        set(field)
                        == set("gdn ple tail pooled kv mtp stale dead pooled_full ple_prev".split()),
                        "fields",
                    )
                    field["detail"] = gdn.decode()
                    field["length"] = int(length)
                    witnesses.append(BYTE(line + gdn))

                result = s.step(context, prefix, labels, resume, reads, validate=inspect)
                key = (start, pattern, phase)
                live_n = len(prefix) + len(labels) - 1
                check(field["length"] == live_n, "confirmed cells")
                if key not in seen:
                    seen[key] = (result, field)
                    continue
                old, before = seen[key]
                check(result == old, "committed repeat")
                changed = [k for k in before if field[k] != before[k]]
                n = (-live_n) % 4
                zero = (
                    1469598103934665603 * pow(1099511628211, n * 10 * 2 * 2 * (128 + 16), 2**64) % (2**64)
                )
                print(
                    "field",
                    key,
                    live_n,
                    n,
                    changed,
                    before["stale"],
                    field["stale"],
                    f"{zero:016x}",
                    flush=True,
                )
                if changed:
                    delta.append((len(witnesses) - 17, changed))
    check(len(witnesses) == 32 and len(seen) == 16, "sequence")
    digest = BYTE("\n".join(witnesses).encode())
    print("witness", digest, delta, flush=True)
    check(digest == WITNESS and delta == [(i, ["stale"]) for i in (0, 1, 3, 5)], "unresolved full state")
    validate(work)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("diagnostic state")

    signal.signal(signal.SIGALRM, expired)
    os.umask(0o077)
    work = Path(os.environ["STRATA_ROW_SEAM"]).resolve(strict=True)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(1500)
        validate(work)
        live.main(lambda run: run(live.packed.ORIGINAL, test=measure, work=work))
        signal.alarm(0)
