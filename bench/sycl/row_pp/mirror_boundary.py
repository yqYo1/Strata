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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mirror_time as timing
from bytes_time import LOCK, ROOT, check, git, public, row_long, suite

BASE = timing.service.pp_link.CAPACITY
ORDER = (1, 0, 0, 1, 0, 1, 1, 0)
MAX = 32 << 20
KNOWN = (
    "d1b806cb180e69b75ce3d629fbf96b9d02be14f31316f8e737aded044776b8e6",
    "fc531ac3846b761f33488bb04f79bd0c6ebe88973a342ab762e53d364a5836a4",
    "e052c3a56404fb87d1b54da32ac5cf68c21263bee9478c004c73df84dc87c9b7",
)


class Probe(timing.Mirror):
    levels = (0, 1)

    def verify(self):
        super().verify()
        path = Path(__file__).resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
              "cold TG boundary")

    def configure(self, args, child):
        super().configure(args, child)
        check("STRATA_LAYER_HASH_FILE" not in child and "STRATA_DOORBELL_CHECK" not in child,
              "unaltered doorbells")
        self.path = Path(child["HOME"]) / "layers"
        check(not self.path.exists() and not self.path.is_symlink(), "fresh host observations")
        child.update(STRATA_STATE_HASH_GDN="1", STRATA_LAYER_HASH_FILE=str(self.path),
                     STRATA_QWEN4_DECODE_ROUTES="1")


def compare(tag, base, current):
    first = next((i for i, (a, b) in enumerate(zip(base, current)) if a != b), min(len(base), len(current)))
    if first == len(base) == len(current):
        return True
    print("first", tag, first, len(base), len(current), flush=True)
    if tag in ("route", "residency", "x_ids"):
        print("first window and layer", tag, *divmod(first, 40), flush=True)
    if tag != "thought_blocks":
        for a in (base, current):
            if first < len(a):
                v = a[first]
                print("at", tag, (v.hex() if isinstance(v, bytes) else v), flush=True)
    return False


def fingerprint(data, path, row):
    tags = re.findall(rb"^strata prefill: GDN_HASH ([a-f0-9 ]+)$", data, re.M)
    check(len(tags) == 1 and len(tags[0].split()) == 30 and
          all(len(h) == 4 for h in tags[0].split()), ("PP state", tags))
    print("PP GDN", tags[0].decode(), flush=True)
    check(path.is_file() and not path.is_symlink() and path.stat().st_size < MAX, "host samples")
    raw = path.read_bytes()
    host = raw.splitlines()
    routes = re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M)
    check(len(routes) % 40 == 0 and 0 < len(routes) <= (row["engine_generated"]+2)*40,
          "route frames")
    count = len(routes) // 40 - 1
    steps = [int(r[1]) for r in routes[40::40]]
    check(count > 0 and count + row["drafts_accepted"] - row["engine_generated"] in (0, 1)
          and steps[0] == 1 and all(1 <= n <= 8 for n in steps) and
          sum(n-1 for n in steps) == row["drafts_offered"], "window accounting")
    check(len(host) == len(routes) == 40 * (count + 1) and raw.endswith(b"\n"), "layer observations")
    logical = []
    full = []
    x = []
    packed = hashlib.sha256()
    ids = hashlib.sha256()
    live_x = hashlib.sha256()
    for j, (layer, width, group) in enumerate(routes):
        w, l = divmod(j, 40)
        n = 3 if not w else steps[w - 1]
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
    observed = ids.hexdigest(), packed.hexdigest(), live_x.hexdigest()
    return observed == KNOWN, {"pp_gdn": tags[0].split(), "route": logical, "residency": full,
                               "x_ids": x, "width": steps}


def trial(_, unused, overlay, *, mode, reference, observer=Probe):
    check(overlay == public.live.packed.ORIGINAL, "original")

    def request(proc, key, pid, model):
        before = suite.load_counters(pid)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            row = row_long.measure(
                public.api, public.http.route, check, proc, key, pid, model, "ja", trace="client", qk=True
            )
        suite.pressure(before, suite.load_counters(pid))
        (line,) = re.findall(r"^client (.+)$", log.getvalue(), re.M)
        result = json.loads(line)
        print("client", line, flush=True)
        (match,) = re.findall(r"^diagnostic reference match (True|False)$", log.getvalue(), re.M)
        n, stream = re.findall(r"^diagnostic blocks (\d+) ([0-9a-f]+)$", log.getvalue(), re.M)[0]
        blocks = re.findall(r"[0-9a-f]{16}", stream)
        check(len(blocks) == (int(n) + 15) // 16 and result["finish"] == "stop", "client blocks")
        return row, match == "True", blocks

    policy = observer(mode)

    def inspect(data, profile, response):
        row, matches, blocks = response
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data, re.I | re.M,
            ),
            "worker",
        )
        plans, sweeps = public.prefill(data, profile, 16384)
        check(len(plans) == 1 and plans[0][:4] == (1, 32765, 16384, 2048)
              and [v[1] for v in sweeps] == [16384, 16381], "macro windows")
        policy.evidence(data)
        timing.service.service(data, [row], "ja", mode, audit=True)
        routed, parts = fingerprint(data, policy.path, row)
        parts["thought_blocks"] = blocks
        if reference:
            ok = all([compare(tag, reference[tag], values) for tag, values in parts.items()])
        else:
            reference.update(parts)
            ok = True
        print("result", mode, int(matches), int(routed), int(ok), flush=True)
        return matches and routed and ok

    return public.drive(BASE, overlay, 16384, request, inspect, instrument=policy)


def main():
    Probe(0).verify()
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
    Probe(0).verify()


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
