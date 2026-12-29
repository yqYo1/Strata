"""Localize two-window Japanese PP changes without adding a GPU operation."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_time as service
import mirror_boundary as boundary
import shift_proof as proof
from bytes_time import ROOT, LOCK, check, git, public

LENGTH = 32765
SOURCES = (__file__, boundary.__file__, boundary.timing.__file__, boundary.timing.probe.__file__)
HEX = rb" ([0-9a-f]{16})"


def observations(data):
    """Return six independent series in physical layer and absolute PP position order."""
    out = {}
    for tag, columns, start, step in (
        (b"ROWPPHOST", ("ids", "weights"), 0, 1),
        (b"ROWPPKV", ("k", "ks", "v", "vs"), 3, 4),
    ):
        entries = re.findall(rb"^" + tag + rb" (\d+) (\d+) (\d+)" + HEX * len(columns) + rb"$", data, re.M)
        expected = [(l, i, min(128, LENGTH - i)) for l in range(start, 40, step) for i in range(0, LENGTH, 128)]
        check(len(expected) == len(entries) == data.count(tag + b" "), ("coverage", tag, len(entries)))
        for item, key in zip(entries, expected, strict=True):
            check(tuple(map(int, item[:3])) == key, ("layer, row or final extent", tag, key, item))
        for j, name in enumerate(columns, 3):
            values = [(key[0], key[1], item[j]) for key, item in zip(expected, entries, strict=True)]
            out[name] = values
            print("series", name, len(values), hashlib.sha256(b"".join(h for _, _, h in values)).hexdigest(),
                  flush=True)
    return out


def compare(previous, current):
    check(previous.keys() == current.keys(), "incomplete PP baseline")
    identical = True
    for name, series in current.items():
        changes = {}
        for (l, pos, h), (layer, start, ref) in zip(series, previous[name], strict=True):
            check((l, pos) == (layer, start), "PP keys")
            if h != ref:
                changes.setdefault((pos // 16384, l), []).append((pos, ref, h))
        for (window, layer), group in sorted(changes.items()):
            pos, a, b = group[0]
            print("changed", name, window, layer, len(group), pos, group[-1][0], a.decode(), b.decode(), flush=True)
            identical = False
    return identical


class Packed(service.Stage):
    option = proof.OPTION
    protocol = proof
    levels = (0,)

    def verify(self):
        super().verify()
        for source in SOURCES:
            path = Path(source).resolve()
            check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
                  str(path))

    def configure(self, args, child):
        super().configure(args, child)
        check(args[args.index("--prompt-cache") + 1] == "2"
              and not set(child).intersection({"STRATA_ROW_TG_MIRROR", "STRATA_ROW_TG_TAIL",
                  "STRATA_ROW_ROUTE_FILE", "STRATA_ROW_CHECK_COPY", "STRATA_LAYER_HASH_FILE",
                  "STRATA_DOORBELL_CHECK", "STRATA_QWEN4_DECODE_ROUTES", "STRATA_TRACE"}),
              "cold PP control")
        self.path = Path(child["HOME"]) / "layers"
        check(not self.path.exists() and not self.path.is_symlink(), "private host trace")
        child.update(STRATA_ROW_PP_HOST_TRACE="1", STRATA_STATE_HASH_GDN="1",
                     STRATA_LAYER_HASH_FILE=str(self.path), STRATA_QWEN4_DECODE_ROUTES="1")

    def evidence(self, data):
        super().evidence(data)
        check(not any(word in data for word in (b"ROWPVSHIFT ", b"ROWBYTEOK ", b"MIRRORLOAD ")),
              "PP-only packed baseline")
        clocks = re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) (\d+) (\d+)$", data, re.M)
        check([c[0] for c in clocks] == [b"pp", b"refill", b"gap", b"tg"], "CPU clock")
        print("phase us", [(p.decode(), int(w), int(u) + int(s), int(v), int(r))
                           for p, w, u, s, v, r in clocks], flush=True)
        self.samples = observations(data)


def main():
    Packed(0).verify()
    reference = {}
    initial = {}
    first_ok = True

    def exercise(run):
        nonlocal first_ok
        for i in range(8):
            print("cold", i, flush=True)
            current = Packed(0)
            passed = run(public.live.packed.ORIGINAL, test=boundary.trial, mode=0,
                         reference=reference, observer=lambda _: current)
            if i == 0:
                initial.update(current.samples)
                first_ok = passed
                continue
            same = compare(initial, current.samples)
            print("verdict", i, int(first_ok), int(passed), int(same), flush=True)
            check(first_ok and passed and same, "Japanese PP comparison")
        print("cold complete", flush=True)

    public.live.main(exercise)
    Packed(0).verify()


if __name__ == "__main__":
    def timeout(*_):
        raise TimeoutError("Japanese PP evidence")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(7200)
        main()
        signal.alarm(0)
