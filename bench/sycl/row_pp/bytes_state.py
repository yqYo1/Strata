"""Compare the recurrent PP state and first host-visible verifier differences on summary."""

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
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_time as live
from bytes_time import ROOT, LOCK, check, public, git, row_long

BASE = live.pp_link.CAPACITY
PIN = "c1771921d5b2e1fe95054adeddb8e3df303f209b"
ORDER = (7, 0, 2, 2, 0)


def verify_source():
    paths = [
        "bench/sycl/row_pp/" + x + ".py" for x in ("bytes_proof", "bytes_time", "dual_http", "dual_suite")
    ]
    paths.append("bench/sycl/row_long.py")
    git(ROOT, "merge-base", "--is-ancestor", PIN, sys.argv[1])
    git(ROOT, "diff", "--exit-code", PIN, sys.argv[1], "--", *paths)
    path = Path(__file__).resolve()
    check(
        path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
        "boundary probe",
    )


class Probe(live.Stage):
    def __init__(self, mode, path):
        super().__init__(mode)
        self.path = path
        self.log = None

    def verify(self):
        verify_source()
        super().verify()

    def configure(self, args, child):
        super().configure(args, child)
        check(
            not set(child).intersection(
                (
                    "STRATA_LAYER_HASH_FILE",
                    "STRATA_ROW_ROUTE_FILE",
                    "STRATA_QWEN4_DECODE_ROUTES",
                    "STRATA_TRACE",
                    "STRATA_ROW_CHECK_POLICY",
                )
            ),
            "probe isolation",
        )
        check("STRATA_STATE_HASH_GDN" not in child, "unexpected state observer")
        child["STRATA_STATE_HASH_GDN"] = "1"
        child["STRATA_ROW_ROUTE_FILE"] = str(self.path)
        child["STRATA_LAYER_HASH_FILE"] = str(self.path.with_name("host"))
        if self.mask == 7:
            child["STRATA_ROW_PP_E2M1_CHECK"] = "1"
        self.log = Path(child["HOME"]) / "worker.log"

    def report(self):
        if not self.log or not self.log.is_file():
            return
        with self.log.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            tail = os.pread(f.fileno(), 2 << 20, max(0, size - (2 << 20)))
            print(
                "PP witness",
                [l[:100] for l in tail.splitlines() if l.startswith(b"ROWBYTE")][-4:],
                flush=True,
            )


def compare(tag, base, current):
    first = next((i for i, (a, b) in enumerate(zip(base, current)) if a != b), min(len(base), len(current)))
    if first == len(base) == len(current):
        return True
    print("first", tag, first, len(base), len(current), flush=True)
    if tag == "GDN":
        print("first PP GDN layer", (first // 3) * 4 + first % 3, flush=True)
    elif tag != "thought_blocks":
        print("window/layer (0 is PP)", divmod(first, 40), flush=True)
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
    # The prefill controller reads all GDN states after queues.finish().
    (record,) = re.findall(rb"^strata prefill: GDN_HASH (.+)$", data, re.M)
    gdn = record.split()
    check(len(gdn) == 30 and all(re.fullmatch(rb"[0-9a-f]{4}", h) for h in gdn), "recurrent fingerprint")
    print("GDN", b" ".join(gdn).decode(), flush=True)
    hp = path.with_name("host")
    check(hp.is_file() and not hp.is_symlink() and hp.stat().st_size <= 32 << 20, "host fingerprint")
    lines = hp.read_bytes().splitlines()
    check(len(lines) == len(logical), "host coverage")
    inputs = []
    for j, line in enumerate(lines):
        window, layer = divmod(j, 40)
        w, l, n, *fields = line.split()
        check(
            (int(w), int(l), int(n)) == (window, layer, widths[window])
            and len(fields) == 4
            and all(re.fullmatch(rb"[0-9a-f]{16}", v) for v in fields),
            "window coverage",
        )
        # X is only published on a miss. W is unpublished and Y includes
        # stale resident lanes. The second hash always covers the route IDs.
        inputs.append(fields[1] + b"/" + (fields[0] if 0 in placement[j] else b"-"))
    print(
        "inputs",
        len(inputs),
        sum(0 in x for x in placement),
        hashlib.sha256(b"\n".join(inputs)).hexdigest(),
        flush=True,
    )
    return {"GDN": gdn, "route": logical, "residency": placement, "slots": owners, "input": inputs}


def trial(_, unused, overlay, *, mode, reference):
    check(overlay == public.live.packed.ORIGINAL, "original")

    def request(proc, key, pid, model):
        time.sleep(2.2)
        before = live.suite.load_counters(pid)
        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                row = row_long.measure(
                    public.api,
                    public.http.route,
                    check,
                    proc,
                    key,
                    pid,
                    model,
                    "summary",
                    trace="client",
                    qk=True,
                )
        except BaseException:
            probe.report()
            raise
        live.suite.pressure(before, live.suite.load_counters(pid))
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

        probe = Probe(mode, path)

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
            live.proof.coverage(data, mode, int(mode == 7), (16384, 16381))
            plans, sweeps = public.prefill(data, profile, 16384)
            check(
                len(plans) == 1
                and plans[0][:4] == (1, 32765, 16384, 2048)
                and [v[1] for v in sweeps] == [16384, 16381],
                "macro windows",
            )
            live.service(data, [row], "summary", mode)
            parts = direct(data, path, row, profile)
            parts["thought_blocks"] = blocks
            if reference:
                checks = [compare(tag, reference[tag], values) for tag, values in parts.items()]
                ok = all(checks)
            else:
                reference.update(parts)
                ok = True
            print("result", mode, int(matches), int(ok), flush=True)
            return matches and ok

        return public.drive(BASE, overlay, 16384, request, inspect, instrument=probe)


def main():
    verify_source()
    live.Stage(0).verify()
    ref = {}

    def exercise(run):
        ok = True
        for i, mode in enumerate(ORDER):
            print("probe", i, mode, flush=True)
            current = run(public.live.packed.ORIGINAL, test=trial, mode=mode, reference=ref)
            ok = ok and current
            if i >= 1:
                check(ok, "changed summary state, generation or placement")
        print("probe complete", len(ORDER), flush=True)

    public.live.main(exercise)
    live.Stage(0).verify()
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
