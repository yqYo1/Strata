"""Localize cold Japanese drift at the PP suffix and TG slot assignments."""

from array import array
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
ORDER = (2, 2, -1, -1, -1, -1, 2, 2)
RESIDENT = "fc531ac3846b761f33488bb04f79bd0c6ebe88973a342ab762e53d364a5836a4"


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
        child["STRATA_ROW_ROUTE_FILE"] = str(self.path)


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


def direct(data, path, row, profile):
    check(
        not re.search(
            rb"^(?:Q4 routes |ROWRECENT |ROWRAMP |ROWREGIME |ROWDECAY |strata decode timing:)", data, re.M
        ),
        "unexpected trace",
    )
    check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 << 20, "host packet")
    raw = path.read_bytes()
    codes = array("i")
    codes.frombytes(raw)
    check(codes.itemsize == 4 and sys.byteorder == "little" and len(codes) > 10240, "format")
    initial = [-1] * 10240
    for slot, (l, e) in enumerate(profile.ranks[:2018]):
        initial[l * 256 + e] = slot
    check(codes[:10240].tolist() == initial, "start placement")
    at = 10240
    widths = []
    logical = []
    placement = []
    owners = []
    ids = hashlib.sha256()
    resident = hashlib.sha256()
    while at < len(codes):
        slots = {}
        experts = {}
        for l in range(40):
            count = codes[at] - l * 256
            at += 1
            check(count in range(8, 65, 8) and at + count <= len(codes), "route frame")
            n = count // 8
            if not l:
                widths.append(n)
            check(widths[-1] == n, "window stripes")
            cells = codes[at : at + count]
            at += count
            picks = bytes(t & 255 for t in cells)
            for j, v in enumerate(cells):
                slot = (v >> 8) - 1
                key = 256 * l + picks[j]
                check(-1 <= slot < 2018 and experts.setdefault(key, slot) == slot, "split ownership")
                if slot >= 0:
                    check(slots.setdefault(slot, key) == key, "multiple owners")
            check(all(len(set(picks[j : j + 8])) == 8 for j in range(0, count, 8)), "distinct choices")
            logical.append(bytes((l, n)) + picks)
            ids.update(logical[-1])
            placement.append(bytes((v >= 256 for v in cells)))
            resident.update(placement[-1])
            owners.append(cells.tobytes())
    count = len(widths) - 1
    check(
        widths[:2] == [3, 1]
        and at == len(codes)
        and sum(widths[1:]) - count == row["drafts_offered"]
        and count - row["engine_generated"] + row["drafts_accepted"] in (0, 1),
        "commit totals",
    )
    print(
        "direct",
        count,
        len(codes),
        ids.hexdigest(),
        resident.hexdigest(),
        hashlib.sha256(raw).hexdigest(),
        flush=True,
    )
    return ids.hexdigest() == KNOWN and resident.hexdigest() == RESIDENT, {
        "route": logical,
        "residency": placement,
        "slots": owners,
    }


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
        path = Path(d) / "runs"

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
            routed, parts = direct(data, path, row, profile)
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
                check(ok, "changed Japanese placement")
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
