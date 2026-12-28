"""Live, single-setting TG admission. Keep transfer diagnostics out of timing."""

from array import array
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ramp_build as build
import ramp
import demand
from dual_suite import row_long, public, load_counters, pressure, verify_clients
from run import LOCK, ROOT, check, git, digest, command, env, IC

REVISION = "e4d7baa8ac33fc8ade951fc5f5c06c79ce505e1d"
PRODUCTS = {
    "generate.cpp": [1032189, "98c5b1a3295d972a05a9f50946df3f64a6c644cdd23f7bc221f4f787b883649b"],
    "generate.o": [2413776, "a8f74bf991d162e881aa142a84406c8ab23a485237de34e39a49158414d079a2"],
    "strata": [167962640, "6a5ea9a5c1fa320cbf4c4a68a00bf69ef2ee2a19b15333dfde2ba51b8af7ff30"],
}
ORDER = (0, 20, 22, 42, 40)
TASKS = ("summary", "ja")


def work():
    return Path(os.environ["STRATA_TG_LIVE"]).resolve(strict=True)


def validate():
    build.identity(work(), REVISION, PRODUCTS)
    verify_clients()
    check(
        ramp.SOURCE.read_bytes() == git(ROOT, "show", sys.argv[1] + ":bench/sycl/row_tg/ramp.cpp"),
        "replay code",
    )


def recorded():
    git(ROOT, "merge-base", "--is-ancestor", REVISION, sys.argv[1])
    body = (
        git(ROOT, "show", REVISION + ":docs/QWEN4_ARC.md")
        .split(b"##### Live control replay and the promotion tradeoff\n")[1]
        .split(b"##### Test the margin on the unchanged public TG path\n")[0]
    )
    evidence = {}
    for line in body.splitlines():
        if not line.startswith((b"    s 0", b"    j 0")):
            continue
        task, code, *values = line.split()
        mode = int(code)
        if mode not in ORDER:
            continue
        key = task.decode(), mode
        if len(values) == 5:
            n, *counts = map(int, values)
        else:
            check(len(values) == 11 and (mode == 0 or values[-1] == b"1"), "shadow eligibility")
            n = 906 if task == b"s" else 1023
            counts = list(map(int, values[:9]))
        check((*key, n) not in evidence, "duplicate shadow record")
        evidence[key + (n,)] = counts
    check(len(evidence) == 50, "reference coverage")
    return evidence, dict(re.findall(rb"^    seed (\w+) (\w+)$", body, re.M))


class Policy:
    def __init__(self, mode, host):
        self.mode = mode
        self.host = host

    def verify(self):
        validate()
        if self.host:
            p, pin = self.host
            check((p.stat().st_size, digest(p)) == pin, "host replay program")

    def configure(self, args, child):
        self.verify()
        check(
            args[0] == build.pp_link.CAPACITY / "strata"
            and self.mode in ORDER
            and not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay"))
            and args[args.index("--pcie-frac") + 1] == "0"
            and args[args.index("--adapt-async") + 1] == "0"
            and not set(child).intersection(
                (
                    "STRATA_TG_RAMP",
                    "STRATA_ROW_GROUPED_SLOTS",
                    "STRATA_ROW_POLICY",
                    "STRATA_ROW_KEEP_FIRST",
                    "STRATA_DECODE_TIMING",
                    "STRATA_QWEN4_DECODE_ROUTES",
                    "STRATA_ROW_CHECK_POLICY",
                    "UR_ENABLE_LAYERS",
                )
            )
            and child["STRATA_ROW_POOL"] == "4"
            and child["STRATA_QWEN4_LM_MAX_W"] == "16384"
            and child["STRATA_QWEN4_PREFILL_QSA"] == "5"
            and child["STRATA_ROW_PP_BCS"] == "2",
            "TG-only configuration",
        )
        args[0] = work() / "strata"
        child["STRATA_TG_RAMP"] = str(self.mode)
        if self.host:
            demand.Bound.configure(self, args, child)

    def confirm(self, task, packet, book):
        self.verify()
        evidence, known_seeds = book
        seed, raw, counts, volume = packet
        check(hashlib.sha256(seed).hexdigest().encode() == known_seeds[task.encode()], "PP seed")
        program, _ = self.host
        p = subprocess.run(
            [program, "live"],
            cwd=program.parent,
            env=env(),
            input=array("i", [self.mode]).tobytes() + seed + raw,
            capture_output=True,
            timeout=60,
        )
        self.verify()
        check(
            p.returncode == 0 and not p.stderr and len(p.stdout) < 4096,
            ("live policy mismatch", p.returncode, p.stderr[-720:]),
        )
        stops = []
        count, _, hits, misses, jobs, passes, moves, applied, h2d = counts
        for line in p.stdout.splitlines():
            tag, *cols = line.split()
            a, b, c, w, h, m, j, y, host, planned, done, bus, waves, split, peak = map(int, cols)
            check(
                tag == b"replay" and a == 0 and 10 * b + c == self.mode and done == planned, "replay mode"
            )
            stops.append(w)
            result = [host, bus, j, waves]
            if w == count:
                check(
                    (h, m, j, y, host, planned, done, bus)
                    == (hits, misses, jobs, passes, volume, moves, applied, h2d),
                    "live totals",
                )
                result = [m, j, y, host, planned, bus, waves, split, peak]
            check(
                result == evidence[task[0], self.mode, w], ("shadow mismatch", task, self.mode, w, result)
            )
        check(stops == [16, 64, 128, 256, count], "stop coverage")
        print("confirmed", task, self.mode, *counts, volume, flush=True)


def service(data, rows, task, mode):
    clocks = re.findall(rb"^ROWPROCESS .+$", data, re.M)
    sections = [
        re.findall(pattern, data, re.M)
        for pattern in (rb"^ROWLIMIT .+$", rb"^ROWGEN .+$", rb"^strata serve: prompt .+$")
    ]
    check(all(len(g) == len(rows) for g in sections) and len(clocks) == 5 * len(rows), "accounting")
    for i, r in enumerate(rows):
        frames = [*(g[i] for g in sections), *clocks[5 * i : 5 * i + 5]]
        row_long.reconcile(b"\n".join(frames) + b"\n", r, check, reserve=0)
        check(
            r["reused"] == (32765 if i else 0)
            and r["prompt_read"] + r["reused"] == 32769
            and r["engine_generated"] - r["output_tokens"] in (0, 1)
            and r["drafts_offered"] >= r["drafts_accepted"] > 0,
            "cache or counters",
        )
        print(
            "rates",
            task,
            mode,
            i,
            r["prompt_read"],
            r["reused"],
            r["prompt_ms"],
            r["engine_generated"],
            r["decode_ms"],
            r["drafts_accepted"],
            r["drafts_offered"],
            flush=True,
        )


REFERENCES = {
    "s": [
        "b5244cb9e6f396f8bcd88981be3a969c71f479b6c2edeb2536ed204d25df44ad",
        "cd539119617c4687e67c412cece2f983ad3512fed1298048c34605ca18f2a896",
        "d8a9fe58242030f83e466fddc06dbd4fd40126d438554bcc2d8b1bf01e4e3a7d",
    ],
    "j": [
        "3e30fb7b2eea69cb7a9d0d2d0b7809f9b5a6affcc133ca681e92659421b96587",
        "52ea90f5162d3c8887899f53c4a946e7f9bfbc4ddc528cd282046b0ee40a9729",
        "9f316f9516921f813542583c5a3e5bfb4282fb94deea59b5c41415f211d71d93",
    ],
}


def retention(policy, task, pair, signature, prior):
    first, second = pair
    check(
        policy.mode == 0
        and [hashlib.sha256(p[1]).hexdigest() for p in pair] + [signature] == REFERENCES[task[0]],
        "prior live trace and crossed predictions",
    )
    policy.verify()
    program, _ = policy.host
    p = subprocess.run(
        [program, "retention"],
        cwd=program.parent,
        env=env(),
        input=array("i", [0]).tobytes() + first[0] + first[1] + second[0] + second[1],
        capture_output=True,
        timeout=150,
    )
    policy.verify()
    check(
        p.returncode == 0 and not p.stderr and len(p.stdout) < 65536,
        ("retention", p.returncode, p.stderr[-640:]),
    )
    lines = iter(p.stdout.splitlines())
    for a in (0, 42):
        for b in (0, 20, 42):
            for early in (700, 980):
                for steady in (960, 980, 990, 995):
                    check(next(lines) == f"decay {a} {b} {early} {steady}".encode(), "history arm")
                    for stop in (16, 64, 128, 256, second[2][0]):
                        row = next(lines)
                        tag, *fields = row.split()
                        (
                            first_id,
                            gain,
                            floor,
                            w,
                            h,
                            m,
                            j,
                            y,
                            host,
                            issued,
                            done,
                            bus,
                            waves,
                            split,
                            peak,
                        ) = map(int, fields)
                        check(
                            tag == b"replay"
                            and (first_id, gain * 10 + floor, w) == (a, b, stop)
                            and done == issued
                            and 0 < j <= y <= m
                            and h > 0
                            and 0 < waves <= j
                            and peak <= (48 if b else 16)
                            and 1677312 * y <= host <= 1939456 * y
                            and 1677312 * issued <= bus <= 1939456 * issued,
                            "retention work",
                        )
                        if (early, steady) == (700, 980):
                            check(row == prior[a, b, w], "unchanged decay anchor")
                        if w in (16, 64, second[2][0]):
                            print(
                                "memory",
                                task,
                                a,
                                b,
                                early,
                                steady,
                                w,
                                m,
                                j,
                                y,
                                host,
                                done,
                                bus,
                                waves,
                                split,
                                peak,
                                flush=True,
                            )
    check(next(lines, None) is None, "retention coverage")


def follow(policy, task, pair, book, seen, *, test_memory):
    # The low-hit controls end two or three steps past the last tick.
    # No staging or unobserved exchange may bridge the two requests.
    first, second = pair
    policy.confirm(task, first, book)
    check(first[0] == second[0] and first[2][:2] == second[2][:2], "identical prefix and count")
    program, _ = policy.host
    p = subprocess.run(
        [program, "pair"],
        cwd=program.parent,
        env=env(),
        input=array("i", [policy.mode]).tobytes() + first[0] + first[1] + second[0] + second[1],
        capture_output=True,
        timeout=90,
    )
    policy.verify()
    check(
        p.returncode == 0 and not p.stderr and len(p.stdout) < 32768,
        ("live pair", p.returncode, p.stderr[-720:]),
    )
    counts, volume = second[2:]
    count, _, hits, misses, jobs, passes, moves, applied, h2d = counts
    expected = [(a, b, w) for a in ORDER for b in ORDER for w in (16, 64, 128, 256, count)]
    records = []
    prior = {}
    for line in p.stdout.splitlines():
        tag, *cols = line.split()
        a, b, c, w, h, m, j, y, host, planned, done, bus, waves, split, peak = map(int, cols)
        mode = b * 10 + c
        check(tag == b"replay" and done == planned and peak <= (48 if mode else 16), "paired replay")
        records.append((a, mode, w))
        prior[a, mode, w] = line
        if a == mode == policy.mode and w == count:
            check(
                (h, m, j, y, host, planned, done, bus)
                == (hits, misses, jobs, passes, volume, moves, applied, h2d),
                "retry totals",
            )
        if w == count or (a in (0, OTHER) and mode in (0, OTHER)):
            print(
                "carried",
                task,
                policy.mode,
                a,
                mode,
                w,
                h,
                m,
                j,
                y,
                host,
                done,
                bus,
                waves,
                split,
                peak,
                flush=True,
            )
    check(records == expected, "pair spectrum")
    signature = hashlib.sha256(p.stdout).hexdigest()
    check(seen.setdefault(("replay", task), signature) == signature, "changed crossed predictions")
    if test_memory:
        retention(policy, task, pair, signature, prior)
    print("settled", task, policy.mode, signature, *counts, volume, flush=True)


OTHER = 42


def trial(_, ids, overlay, *, mode, task, host, book, seen, repeat=False, test_memory=False):
    check(overlay == public.live.packed.ORIGINAL, "row-v1")
    policy = Policy(mode, host)

    def request(proc, key, pid, model):
        rows = []
        for turn in range(1) if host and not repeat else range(2):
            time.sleep(2.2)
            begin = load_counters(pid)
            r = row_long.measure(
                public.api,
                public.http.route,
                check,
                proc,
                key,
                pid,
                model,
                task,
                qk=True,
                fingerprints=seen,
                model_id=(task, turn),
                prior=[x["id"] for x in rows],
            )
            pressure(begin, load_counters(pid))
            rows.append(r)
        return rows

    def review(data, profile, rows):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            )
            and re.findall(rb"^ROWRAMPSTART (\d+)$", data, re.M) == [str(mode).encode()],
            "service status",
        )
        plans, sweeps = public.prefill(data, profile, 16384)
        check(
            len(plans) == len(rows)
            and plans[0][:4] == (1, 32765, 16384, 2048)
            and (len(rows) == 1 or plans[1] == (0,) * 7)
            and [n for _, n, _, _ in sweeps] == [16384, 16381],
            "unchanged PP",
        )
        service(data, rows, task, mode)
        if not host:
            check(
                not re.search(rb"^(?:Q4 routes |ROWRAMP |ROWRECENT |strata decode timing:)", data, re.M),
                "observer in timing",
            )
            return None
        numbers = public.live.numbers
        grouped = numbers(data, rb"^ROWRAMP (\d+) (\d+)$")
        sizes = list(map(int, re.findall(rb"^Q4 swaps (\d+)$", data, re.M)))
        check(
            grouped == ([(mode, n) for n in sizes] if mode else []) and max(sizes) == (48 if mode else 16),
            "swap path",
        )
        carry = [] if repeat else None

        def part(turn, row, data):
            logical = hashlib.sha256()
            for layer, t, ids in re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M):
                logical.update(bytes((int(layer), int(t))))
                logical.update(bytes(int(c, 16) & 255 for c in ids.split()))
            sig = logical.hexdigest()
            check(seen.setdefault(("logical", task), sig) == sig, "route ID drift")
            packet, counts, volume = demand.pack(data, profile, row, extended=bool(mode), carry=carry)
            check(
                turn or mode or hashlib.sha256(packet).hexdigest() == ramp.REFERENCE[task], "control packet"
            )
            print("logical", task, mode, sig, flush=True)
            return ramp.prefix(data), packet, counts, volume

        if not repeat:
            return part(0, rows[0], data)
        boundary, second = list(re.finditer(rb"^strata serve: prompt \d+ tokens = .+$", data, re.M))
        chunks = data[: boundary.end()], data[boundary.end() :]
        return tuple(part(i, row, d) for i, (row, d) in enumerate(zip(rows, chunks)))

    packet = public.drive(build.pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)
    if repeat:
        follow(policy, task, packet, book, seen, test_memory=test_memory)
    elif host:
        policy.confirm(task, packet, book)


def main(stage):
    validate()
    print("policy check", stage, sys.argv[1], work(), flush=True)
    if stage == "verify":
        return
    check(stage in ("audit", "time", "pair", "retention"), "stage")
    book = recorded()
    with tempfile.TemporaryDirectory(prefix="strata-tg-live-") as tmp:
        host = None
        seq = [(t, m) for m in ORDER for t in TASKS]
        seq += list(reversed(seq))
        if stage in ("audit", "pair", "retention"):
            program = Path(tmp) / "component"
            args = [
                IC + "/bin/icpx",
                "-O3",
                "-std=c++20",
                "-march=znver3",
                "-fp-model=precise",
                "-ffp-contract=off",
            ]
            print(command(args + [ramp.SOURCE, "-o", program], tmp, env(), 120))
            host = program, (program.stat().st_size, digest(program))
            print("host replay", host[1], flush=True)
            seq = [(TASKS[0], m) for m in ORDER] + [(TASKS[1], m) for m in reversed(ORDER)]

        if stage == "pair":
            check(OTHER in ORDER[1:], "paired control")
            seq = [(TASKS[0], 0), (TASKS[0], OTHER), (TASKS[1], OTHER), (TASKS[1], 0)]

        if stage == "retention":
            seq = [(task, 0) for task in TASKS]

        def compare(run):
            seen = {}
            for task, mode in seq:
                print("policy", task, mode, flush=True)
                run(
                    public.live.packed.ORIGINAL,
                    test=trial,
                    task=task,
                    mode=mode,
                    host=host,
                    book=book,
                    seen=seen,
                    repeat=stage in ("pair", "retention"),
                    test_memory=stage == "retention",
                )

        public.live.main(compare)
        Policy(0, host).verify()
    print("policies complete", stage, len(seq), flush=True)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("live admission")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        stage = os.environ["STRATA_TG_STAGE"]
        signal.alarm({"verify": 540, "audit": 8000, "time": 15300, "pair": 5400, "retention": 3600}[stage])
        main(stage)
        signal.alarm(0)
