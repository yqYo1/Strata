"""Localize cold Japanese drift at the PP suffix and TG CPU boundaries."""

import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ramp_live as live
from ramp_live import ROOT, LOCK, check, public, git, row_long

BASE = live.build.pp_link.CAPACITY
PIN = "98109e1adbf16b765709b14e3da315f417291d6d"
KNOWN = "d1b806cb180e69b75ce3d629fbf96b9d02be14f31316f8e737aded044776b8e6"
ORDER = (2, -1, -1, 2, -1, 2, 2, -1)
MAX = 32 << 20


def verify_source():
    files = [
        "bench/sycl/row_tg/" + x
        for x in ("ramp_live.py", "ramp.py", "ramp.cpp", "demand.py", "ramp_build.py", "ramp.hpp")
    ] + ["bench/sycl/row_long.py", "bench/sycl/row_pp/dual_http.py", "bench/sycl/row_pp/dual_suite.py"]
    here = Path(__file__).resolve()
    git(ROOT, "merge-base", "--is-ancestor", PIN, sys.argv[1])
    git(ROOT, "diff", "--exit-code", PIN, sys.argv[1], "--", *files)
    for f in [*files, str(here.relative_to(ROOT))]:
        check((ROOT / f).read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + f), f)


class Probe:
    def __init__(self, mode, path):
        self.path = path
        self.mode = mode
        self.policy = None if mode == -1 else live.Policy(mode, None)

    def verify(self):
        verify_source()
        if self.policy:
            self.policy.verify()
        else:
            live.verify_clients()  # public.drive verifies the capacity image before and after.

    def configure(self, args, child):
        check(args[0] == BASE / "strata" and self.mode in (-1, 2) and not self.path.exists(), "entry")
        if self.policy:
            self.policy.configure(args, child)
        else:
            self.verify()
        check(
            child["STRATA_ROW_POOL"] == "4"
            and not set(child).intersection(
                (
                    "STRATA_ROW_CHECK_POLICY",
                    "STRATA_DOORBELL_CHECK",
                    "STRATA_LAYER_HASH_FILE",
                    "STRATA_ROW_ROUTE_FILE",
                    "STRATA_QWEN4_DECODE_ROUTES",
                    "STRATA_ROW_KEEP_FIRST",
                    "STRATA_DECODE_TIMING",
                    "STRATA_TRACE",
                    "UR_ENABLE_LAYERS",
                )
            )
            and args[args.index("--pcie-frac") + 1] == "0"
            and not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay")),
            "standard automatic policy",
        )
        child.update(
            STRATA_ROW_CHECK_POLICY="1",
            STRATA_QWEN4_DECODE_ROUTES="1",
            STRATA_LAYER_HASH_FILE=str(self.path),
        )


def compare(tag, base, current):
    first = next((i for i, (a, b) in enumerate(zip(base, current)) if a != b), min(len(base), len(current)))
    if first == len(base) == len(current):
        return True
    print("first", tag, first, len(base), len(current), flush=True)
    if tag != "thought_blocks":
        for a in (base, current):
            if first < len(a):
                v = a[first]
                print("at", tag, (v.hex() if isinstance(v, bytes) else v), flush=True)
    return False


def fingerprint(data, path, row):
    numbers = public.live.numbers
    steps = numbers(data, rb"^ROWRECENT (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    count = len(steps)
    check(
        count
        and sum(s[1] for s in steps) == row["drafts_accepted"]
        and sum(s[2] for s in steps) == row["drafts_offered"]
        and count + row["drafts_accepted"] - row["engine_generated"] in (0, 1)
        and all(s[0] == i and 0 <= s[1] <= s[2] <= 7 for i, s in enumerate(steps, 1)),
        "windows",
    )
    check(path.is_file() and not path.is_symlink() and path.stat().st_size < MAX, "host samples")
    raw = path.read_bytes()
    host = raw.splitlines()
    routes = re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M)
    check(len(host) == len(routes) == 40 * (count + 1) and raw.endswith(b"\n"), "layer observations")
    logical = []
    full = []
    x = []
    packed = hashlib.sha256()
    ids = hashlib.sha256()
    live_x = hashlib.sha256()
    for j, (layer, width, group) in enumerate(routes):
        w, l = divmod(j, 40)
        n = 3 if not w else 1 + steps[w - 1][2]
        codes = [int(c, 16) for c in group.split()]
        check(
            (int(layer), int(width)) == (l, n)
            and len(codes) == 8 * n
            and max(codes) < 512
            and all(len({v & 255 for v in codes[b : b + 8]}) == 8 for b in range(0, len(codes), 8)),
            "route",
        )
        number, index, t, *h = host[j].split()
        check(
            (int(number), int(index), int(t)) == (w, l, n)
            and len(h) == 4
            and all(re.fullmatch(rb"[a-f0-9]{16}", s) for s in h),
            ("host sample", j, number, index, t),
        )
        logical.append(bytes((l, n)) + bytes(v & 255 for v in codes))
        full.append(bytes(v >> 8 for v in codes))
        ids.update(logical[-1])
        packed.update(full[-1])
        # doorbell_publish_res skips X when every row hits. W is not
        # published here. The y buffer can have unused resident lanes.
        # Never compare those bytes. Keep the ID hash as a separate check.
        x.append((h[1], h[0] if 0 in full[-1] else b"-"))
        live_x.update(b"/".join(x[-1]) + b"\n")
    print(
        "boundary",
        count,
        len(host),
        sum(item[1] != b"-" for item in x),
        ids.hexdigest(),
        packed.hexdigest(),
        live_x.hexdigest(),
        flush=True,
    )
    return ids.hexdigest() == KNOWN, {"route": logical, "residency": full, "x_ids": x, "draft": steps}


def trial(_, unused, overlay, *, mode, reference):
    check(overlay == public.live.packed.ORIGINAL, "original")

    def request(proc, key, pid, model):
        before = live.load_counters(pid)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            row = row_long.measure(
                public.api, public.http.route, check, proc, key, pid, model, "ja", trace="client", qk=True
            )
        live.pressure(before, live.load_counters(pid))
        (line,) = re.findall(r"^client (.+)$", log.getvalue(), re.M)
        result = json.loads(line)
        print("client", line, flush=True)
        (match,) = re.findall(r"^diagnostic reference match (True|False)$", log.getvalue(), re.M)
        n, stream = re.findall(r"^diagnostic blocks (\d+) ([0-9a-f]+)$", log.getvalue(), re.M)[0]
        blocks = re.findall(r"[0-9a-f]{16}", stream)
        check(len(blocks) == (int(n) + 15) // 16 and result["finish"] == "stop", "client blocks")
        return row, match == "True", blocks

    with tempfile.TemporaryDirectory(prefix="strata-handoff-") as d:
        path = Path(d) / "layers"

        def inspect(data, profile, response):
            row, matches, blocks = response
            check(
                not re.search(
                    rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|stall report|watchdog abort|^FATAL |^ERR ",
                    data,
                    re.I | re.M,
                ),
                "worker",
            )
            check(
                re.findall(rb"^ROWRAMPSTART (\d+)$", data, re.M) == ([] if mode == -1 else [b"2"])
                and re.findall(rb"^ROWREGIME (.+)$", data, re.M) == ([] if mode == -1 else [b"0 0 0"])
                and not re.search(rb"^ROWRAMP ", data, re.M),
                "cold policy",
            )
            plans, sweeps = public.prefill(data, profile, 16384)
            check(
                len(plans) == 1
                and plans[0][:4] == (1, 32765, 16384, 2048)
                and [v[1] for v in sweeps] == [16384, 16381],
                "macro windows",
            )
            live.service(data, [row], "ja", mode)
            routed, parts = fingerprint(data, path, row)
            parts["thought_blocks"] = blocks
            if reference:
                checks = [compare(tag, reference[tag], values) for tag, values in parts.items()]
                ok = all(checks)
            else:
                reference.update(parts)
                ok = True
            print("result", mode, int(matches), int(routed), int(ok), flush=True)
            return matches and routed and ok

        return public.drive(BASE, overlay, 16384, request, inspect, instrument=Probe(mode, path))


def main():
    verify_source()
    live.validate()
    ref = {}

    def exercise(run):
        ok = True
        for i, mode in enumerate(ORDER):
            print("probe", i, mode, flush=True)
            current = run(public.live.packed.ORIGINAL, test=trial, mode=mode, reference=ref)
            ok = ok and current
            if i:
                check(ok, "changed Japanese boundary")
        print("probe complete", len(ORDER), flush=True)

    public.live.main(exercise)
    live.validate()
    verify_source()


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("boundary")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(6400)
        main()
        signal.alarm(0)
