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

COLD_REFERENCE = "e4d7baa8ac33fc8ade951fc5f5c06c79ce505e1d"
REVISION = "0f674e59b21b9d4764201a46ce7e930e6c271114"
PRODUCTS = {
    "generate.cpp": [1032645, "97a3cdfee1b7129db722a97118ce901551c84186ec782f4fe4e68e17f39abb2e"],
    "generate.o": [2416416, "8e8ee4a2d403eaf8d51048ec2fc7fd149b4897c72106eea84c4a18a85b720e60"],
    "strata": [167966736, "2a866f6d2192b36ee5323a755b1cd4597e0425807f7d8e996ad15db320b86fe9"],
}
SEQUENCE = (0, 1, 3, 2)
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
    git(ROOT, "merge-base", "--is-ancestor", COLD_REFERENCE, sys.argv[1])
    body = (
        git(ROOT, "show", COLD_REFERENCE + ":docs/QWEN4_ARC.md")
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


# Independent repeat projections from a14e04aad5. At snapshots 16, 64 and
# the full request: misses, jobs, passes, host bytes, moves, requested
# uploads, worker rounds, split events, largest batch.
WARM = {
    ("summary", 0): {
        16: [5404, 4003, 4330, 8217751552, 64, 122290176, 934, 141, 16],
        64: [17303, 12940, 13876, 26282483712, 256, 487587840, 3284, 901, 16],
        906: [214768, 172274, 179735, 339850602496, 3220, 6122889216, 44992, 14040, 16],
    },
    ("summary", 1): {
        16: [5430, 4013, 4346, 8249044992, 64, 122552320, 937, 140, 16],
        64: [17363, 12966, 13912, 26351255552, 256, 488112128, 3290, 909, 16],
        906: [214868, 172326, 179802, 339979235328, 3220, 6123151360, 44999, 14044, 16],
    },
    ("summary", 2): {
        16: [5453, 4028, 4362, 8279289856, 64, 122028032, 940, 137, 16],
        64: [17499, 13040, 14007, 26537601024, 256, 487849984, 3300, 885, 16],
        906: [213810, 171594, 179015, 338494302208, 3048, 5791924224, 44871, 14057, 16],
    },
    ("summary", 3): {
        16: [5465, 4029, 4368, 8291188736, 64, 122028032, 940, 136, 16],
        64: [17537, 13044, 14018, 26558672896, 256, 487849984, 3300, 891, 16],
        906: [213848, 171598, 179026, 338515374080, 3048, 5791924224, 44871, 14063, 16],
    },
    ("ja", 0): {
        16: [14126, 8692, 10260, 19526049792, 64, 122814464, 1723, 15, 16],
        64: [26271, 18882, 20783, 39459678208, 256, 487587840, 4267, 696, 16],
        1023: [185885, 153767, 159157, 301224196096, 3376, 6422036480, 44843, 20212, 16],
    },
    ("ja", 1): {
        16: [14298, 8769, 10370, 19732836352, 64, 122814464, 1732, 16, 16],
        64: [26439, 18961, 20896, 39675428864, 256, 487587840, 4280, 712, 16],
        1023: [186022, 153815, 159240, 301380976640, 3376, 6422036480, 44854, 20228, 16],
    },
    ("ja", 2): {
        16: [14129, 8691, 10261, 19525892096, 64, 123076608, 1720, 16, 16],
        64: [26367, 18961, 20863, 39606970368, 256, 487587840, 4276, 699, 16],
        1023: [185404, 153635, 158995, 300898469888, 3105, 5903783936, 44828, 20290, 16],
    },
    ("ja", 3): {
        16: [14303, 8771, 10373, 19736033280, 64, 122814464, 1730, 16, 16],
        64: [26598, 19077, 21016, 39895318528, 256, 487063552, 4290, 706, 16],
        1023: [185634, 153748, 159146, 301183987712, 3107, 5907662848, 44843, 20300, 16],
    },
}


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
            and self.mode in SEQUENCE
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

    def confirm(self, task, pair, book):
        self.verify()
        evidence, known_seeds = book
        first, second = pair
        cold = 42 if self.mode & 1 else 0
        check(
            hashlib.sha256(first[0]).hexdigest().encode() == known_seeds[task.encode()]
            and first[0] == second[0]
            and first[2][:2] == second[2][:2],
            "prefix and counts",
        )
        program, _ = self.host
        p = subprocess.run(
            [program, "handoff"],
            cwd=program.parent,
            env=env(),
            input=array("i", [self.mode]).tobytes() + first[0] + first[1] + second[0] + second[1],
            capture_output=True,
            timeout=90,
        )
        self.verify()
        lines = p.stdout.splitlines()
        check(
            p.returncode == 0 and not p.stderr and len(p.stdout) < 4096 and len(lines) == 10,
            ("live pair", p.returncode, p.stderr[-720:]),
        )
        for turn, (_, _, counts, volume) in enumerate(pair):
            count, _, hits, misses, jobs, passes, moves, applied, h2d = counts
            for i, w in enumerate((16, 64, 128, 256, count)):
                tag, *cols = lines[5 * turn + i].split()
                parent, b, c, n, h, m, j, y, host, planned, done, bus, waves, split, peak = map(int, cols)
                check(
                    tag == b"replay"
                    and n == w
                    and (parent, 10 * b + c) == ((cold, 0) if turn else (0, cold))
                    and planned == done,
                    "replay mode",
                )
                full = [m, j, y, host, planned, bus, waves, split, peak]
                if w == count:
                    check(
                        (h, m, j, y, host, planned, done, bus)
                        == (hits, misses, jobs, passes, volume, moves, applied, h2d),
                        "live totals",
                    )
                if not turn:
                    check(
                        (full if w == count else [host, bus, j, waves]) == evidence[task[0], cold, w],
                        ("cold shadow", task, self.mode, w, full),
                    )
                elif w in (16, 64, count):
                    check(
                        full == WARM[task, self.mode][w],
                        ("warm shadow", task, self.mode, w, full),
                    )
            print("confirmed", task, self.mode, turn, *counts, volume, flush=True)
        print("settled", task, self.mode, hashlib.sha256(p.stdout).hexdigest(), flush=True)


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


def trial(_, ids, overlay, *, mode, task, host, book, seen):
    check(overlay == public.live.packed.ORIGINAL, "row-v1")
    policy = Policy(mode, host)

    def request(proc, key, pid, model):
        rows = []
        for turn in range(2):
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
            and plans[1] == (0,) * 7
            and [n for _, n, _, _ in sweeps] == [16384, 16381],
            "unchanged PP",
        )
        service(data, rows, task, mode)
        if not host:
            check(
                not re.search(
                    rb"^(?:Q4 routes |ROWRAMP |ROWREGIME |ROWDECAY |ROWRECENT |strata decode timing:)",
                    data,
                    re.M,
                ),
                "observer in timing",
            )
            return None
        numbers = public.live.numbers
        carry = []

        def part(turn, row, data):
            cold = 42 if not turn and mode & 1 else 0
            retain = bool(turn and mode & 2)
            check(
                numbers(data, rb"^ROWREGIME (\d+) (\d+) (\d+)$") == [(row["reused"], cold, int(retain))],
                "reuse policy",
            )
            grouped = numbers(data, rb"^ROWRAMP (\d+) (\d+)$")
            sizes = list(map(int, re.findall(rb"^Q4 swaps (\d+)$", data, re.M)))
            check(
                sizes
                and grouped == ([(cold, n) for n in sizes] if cold else [])
                and max(sizes) == (48 if cold else 16),
                "swap path",
            )
            logical = hashlib.sha256()
            for layer, t, ids in re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M):
                logical.update(bytes((int(layer), int(t))))
                logical.update(bytes(int(c, 16) & 255 for c in ids.split()))
            sig = logical.hexdigest()
            check(
                sig
                == {
                    "summary": "885f37dcdfd0e9917ce8e96434db9c824e1bdfc951f38dd81907c83a7af627b2",
                    "ja": "d1b806cb180e69b75ce3d629fbf96b9d02be14f31316f8e737aded044776b8e6",
                }[task],
                "route ID drift",
            )
            packet, counts, volume = demand.pack(
                data, profile, row, extended=bool(cold), carry=carry, retain=retain
            )
            check(
                turn or cold or hashlib.sha256(packet).hexdigest() == ramp.REFERENCE[task], "control packet"
            )
            print("logical", task, mode, sig, flush=True)
            return ramp.prefix(data), packet, counts, volume

        boundary, second = list(re.finditer(rb"^strata serve: prompt \d+ tokens = .+$", data, re.M))
        chunks = data[: boundary.end()], data[boundary.end() :]
        return tuple(part(i, row, d) for i, (row, d) in enumerate(zip(rows, chunks)))

    packet = public.drive(build.pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)
    if host:
        policy.confirm(task, packet, book)


def main(stage):
    validate()
    print("policy check", stage, sys.argv[1], work(), flush=True)
    if stage == "verify":
        return
    check(stage in ("audit", "time"), "stage")
    book = recorded()
    with tempfile.TemporaryDirectory(prefix="strata-tg-live-") as tmp:
        host = None
        seq = [(t, m) for m in SEQUENCE for t in TASKS]
        seq += list(reversed(seq))
        if stage == "audit":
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
            seq = [(TASKS[0], m) for m in SEQUENCE] + [(TASKS[1], m) for m in reversed(SEQUENCE)]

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
        signal.alarm({"verify": 540, "audit": 8000, "time": 15300}[stage])
        main(stage)
        signal.alarm(0)
