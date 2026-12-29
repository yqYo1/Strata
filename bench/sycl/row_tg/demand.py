"""Bound the serial decode benefit of perfect expert placement on fixed routes."""

from array import array
from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_pp"))
import dual_suite as suite
from dual_suite import public, row_long
from run import ROOT, LOCK, IC, env, command, check, digest, git

BASE = "93d38602f3b44679ae298e75c68e86d91729fdcc"
SOURCE = HERE / "demand.cpp"
HEAD = Path(__file__).resolve()
N = 40 * 256


def verify(work):
    public.verify(work)
    for path in (SOURCE, HEAD, Path(suite.__file__), Path(row_long.__file__), Path(public.__file__)):
        rel = str(path.relative_to(ROOT))
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + rel), rel)
    suite_path = str(Path(suite.__file__).relative_to(ROOT))
    check(Path(suite.__file__).read_bytes() == git(ROOT, "show", BASE + ":" + suite_path), "suite")
    git(ROOT, "merge-base", "--is-ancestor", BASE, sys.argv[1])


def pack(data, profile, row, *, carry=None, trace=None):
    def nums(pattern):
        return public.live.numbers(data, pattern)

    slots = profile.slots(1984)
    check(slots == 2018 and profile.total == 19524485120, "row-v1")
    owners = [l * 256 + e for l, e in profile.ranks[:slots]]
    # A second HTTP request can start with the first request's settled
    # placement. A proposal alone cannot be used to seed the next turn.
    if carry:
        check(
            len(carry) == slots
            and all(
                0 <= k < N and profile.sizes[k // 256] == profile.sizes[old // 256]
                for k, old in zip(carry, owners, strict=True)
            ),
            "carried slot geometry",
        )
        owners = list(carry)
    present = set(owners)
    check(len(present) == slots, "initial owners")
    steps = nums(rb"^ROWRECENT (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    count = len(steps)
    w = count - row["engine_generated"] + row["drafts_accepted"]
    check(
        8 < count <= 4096
        and w in (0, 1)
        and sum(s[1] for s in steps) == row["drafts_accepted"]
        and sum(s[2] for s in steps) == row["drafts_offered"],
        "final EOS accounting",
    )
    batches = sum(bool(s[6]) for s in steps)
    (auto,) = nums(rb"^ROWAUTO (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(auto[:3] == (count, sum(s[3] for s in steps), batches), "automatic exchange")
    check(
        nums(rb"^ROWDECAY (\d+) (\d+)\.(\d+)$")
        == [
            (i, 0, 980000 if i >= 16 and not high else 700000)
            for i, _, _, high, _, _, limit, _ in steps
            if limit
        ],
        "decay",
    )

    # The final three known PP rows are verified in a single window. Check
    # their identity but leave them out of the TG budget and traffic model.
    stream = iter(re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M))
    check(len(re.findall(rb"^Q4 routes ", data, re.M)) == 40 * (count + 1), "all routes")
    values = array("i", (int(i in present) for i in range(N)))
    check(values.itemsize == 4 and sys.byteorder == "little", "trace encoding")
    values.append(count)
    observed = [0] * 5
    # Key by device, shape class, window width, multiplicity. Stay at
    # the grouped job boundary before the kernel splits it into passes.
    jobs = Counter()

    def route(width, emit):
        layers = []
        for l in range(40):
            layer, seen, payload = next(stream)
            cells = [int(c, 16) for c in payload.split()]
            check(int(layer) == l and int(seen) == width and len(cells) == width * 8, "route size")
            for j in range(0, len(cells), 8):
                check(len(set(c & 255 for c in cells[j : j + 8])) == 8, "distinct active experts")
            for c in cells:
                check(c >> 8 == int((l * 256 + (c & 255)) in present), "device assignment")
            if emit:
                values.extend(cells)
                if trace is not None:
                    layers.append(tuple((l * 256 + (c & 255), n, bool(c >> 8)) for c, n in Counter(cells).items()))
                for code, n in Counter(cells).items():
                    check(1 <= n <= width, "group multiplicity")
                    jobs[(code >> 8, int(l >= 5), width, n)] += 1
                cpu = Counter(x for x in cells if x < 256)
                reads = sum((n + 1) // 2 for n in cpu.values())
                observed[0] += len(cells) - cpu.total()
                observed[1] += cpu.total()
                observed[2] += len(cpu)
                observed[3] += reads
                observed[4] += reads * profile.sizes[l]

        if emit and trace is not None:
            trace.append(layers)

    route(3, False)
    lengths = iter(map(int, re.findall(rb"^Q4 swaps (\d+)$", data, re.M)))
    victims = iter(map(int, re.findall(rb"^ROWVICTIM (\d+)$", data, re.M)))
    proposals = iter(nums(rb"^Q4 swap (\d+) (\d+) (\d+) (\d+) (\d+)$"))
    published = iter(nums(rb"^ROWPUBLISHED (\d+) (\d+) (\d+)$"))
    plan = applied = bytes_in = 0
    for i, (number, hits, offers, high, every, cap, limit, first) in enumerate(steps, 1):
        recent = steps[max(0, i - 16) : i]
        kept = sum(r[1] for r in recent)
        expected = (
            len(recent) >= 8 and kept >= 4 * len(recent) and 20 * kept >= 17 * sum(r[2] for r in recent)
        )
        check(
            i == number
            and 0 <= hits <= offers <= 7
            and high == expected
            and first == 1 - high
            and (every, cap) == ((1, 96) if high else (4, 16))
            and limit == (cap if i % every == 0 else 0),
            "historical policy",
        )
        values.extend([offers + 1, hits, limit])
        route(offers + 1, True)
        swaps = next(lengths) if limit else 0
        check(0 <= swaps <= limit, "actual cap")
        values.append(swaps)
        touched = set()
        for _ in range(swaps):
            l, e, old, slot, size = next(proposals)
            v = next(victims)
            up = l * 256 + e
            down = v * 256 + old
            check(
                0 <= l < 40
                and 0 <= v < 40
                and 0 <= old < 256
                and 0 <= e < 256
                and 0 <= slot < slots
                and up not in present
                and owners[slot] == down
                and slot not in touched
                and profile.sizes[l] == size == profile.sizes[v],
                "slot transaction",
            )
            plan += 1
            if i < count:
                check(next(published) == (slot, up, size), "next-window publication")
                bytes_in += size
                applied += 1
            values.extend((up, down))
            touched.add(slot)
            present.remove(down)
            present.add(up)
            owners[slot] = up
    for rows in (stream, lengths, victims, proposals, published):
        check(next(rows, None) is None, "unparsed record")
    check(applied > 0 and len(set(owners)) == len(present) == slots, "final owner bijection")
    check(sum(1 for s in steps if s[6]) == batches, "coverage")
    check(sum(k[3] * v for k, v in jobs.items()) == 320 * sum(s[2] + 1 for s in steps), "all rows")
    for device in range(2):
        mult = [(g, t, m, v) for (d, g, t, m), v in jobs.items() if d == device]
        check(sum(m * v for g, t, m, v in mult) == observed[1 - device], "device entries")
        if not device:
            check(
                sum(v for g, t, m, v in mult) == observed[2]
                and sum(((m + 1) // 2) * v for g, t, m, v in mult) == observed[3],
                "CPU grouping",
            )

        def payload(g):
            return profile.sizes[5 * g]

        def passes(m):
            return m.bit_count() if device else (m + 1) // 2

        byte_pass = sum(v * passes(m) * payload(g) for g, t, m, v in mult)
        if not device:
            check(byte_pass == observed[4], "host payload")
        print(
            "projection device",
            device,
            "equivalent bytes",
            byte_pass,
            "three alone",
            sum(v * payload(g) for g, t, m, v in mult if m == 3),
            "all repeats",
            sum(v * (passes(m) - 1) * payload(g) for g, t, m, v in mult),
            flush=True,
        )
        for group in (0, 1):
            table = [[jobs[device, group, t, m] for m in range(1, t + 1)] for t in range(1, 9)]
            print("projection bins", device, group, table, flush=True)
    digest = hashlib.sha256(values).hexdigest()
    print(
        "trace",
        digest,
        "epochs",
        batches + 1 - int(bool(steps[-1][6])),
        "hits misses jobs traversals host",
        observed,
        "issued published swap bytes",
        plan,
        applied,
        bytes_in,
        "EOS adjustment",
        w,
        flush=True,
    )
    if carry is not None:
        check(plan == applied and not steps[-1][6], "require a settled handoff")
        carry[:] = owners
    return (
        values.tobytes(),
        (count, batches + 1 - int(bool(steps[-1][6])), *observed[:4], plan, applied, bytes_in),
        observed[4],
    )


class Bound:
    def __init__(self, work, compiler_output, identity):
        self.work = work
        self.program = compiler_output
        self.identity = identity

    def verify(self):
        verify(self.work)
        check((self.program.stat().st_size, digest(self.program)) == self.identity, "bound binary")

    def configure(self, args, child):
        self.verify()
        check(
            not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay"))
            and args[args.index("--pcie-frac") + 1] == "0"
            and args[args.index("--adapt-async") + 1] == "0"
            and not set(child).intersection(
                (
                    "STRATA_SYCL_MIRROR_ADAPT",
                    "STRATA_ROW_KEEP_FIRST",
                    "STRATA_ROW_POLICY",
                    "STRATA_ROW_GROUPED_SLOTS",
                )
            )
            and "STRATA_ROW_SHORT" not in child
            and child["STRATA_ROW_POOL"] == "4"
            and child["STRATA_ROW_WORDS"] == "2"
            and child["STRATA_ROW_REPORT"] == "1",
            "production policy",
        )
        child.update(
            STRATA_ROW_CHECK_SLOTS="1",
            STRATA_ROW_CHECK_POLICY="1",
            STRATA_QWEN4_DECODE_ROUTES="1",
            STRATA_QWEN4_RES_CHECK="1",
        )

    def evaluate(self, packet, counts, payload):
        self.verify()
        output = subprocess.run(
            [self.program, "bound"],
            cwd=self.program.parent,
            env=env(),
            input=packet,
            capture_output=True,
            timeout=180,
        )
        self.verify()
        print(output.stdout.decode(), output.stderr.decode(), flush=True)
        check(output.returncode == 0 and not output.stderr, "offline")
        rows = public.live.numbers
        (seen,) = rows(output.stdout, rb"^observed " + rb" ".join([rb"(\d+)"] * 9) + rb"$")
        check(seen == counts, ("matched route counters", seen, counts))
        (result,) = rows(
            output.stdout, rb"^all live saved floor opportunity " + rb" ".join([rb"(\d+)"] * 5) + rb"$"
        )
        traffic, baseline, saved, floor, difference = result
        dual = rows(output.stdout, rb"^dual (\d+) (\d+) (\d+)$")
        check(
            traffic == baseline + saved
            and baseline == payload == floor + difference
            and [s[0] for s in dual] == [1, *range(12, 97, 12)]
            and min(s[2] for s in dual) == dual[-1][2] == traffic - floor,
            "certified interval",
        )
        cases = rows(output.stdout, rb"^feasible (\d+) (\d+) (\d+) (\d+)$")
        check([x[0] for x in cases] == [0, 1, 2, 3] and cases[0][2:] == (0, 0), "forecast cases")
        for policy, avoided, moves, h2d in cases:
            check(
                avoided <= traffic - floor
                and 1677312 * moves <= h2d <= 1939456 * moves
                and (h2d - 1677312 * moves) % 262144 == 0,
                "forecast bounds",
            )
            print(
                "shadow",
                policy,
                "host",
                traffic - avoided,
                "change",
                saved - avoided,
                "H2D change",
                h2d - counts[-1],
                flush=True,
            )
        print("opportunity percent upper", 100 * difference / baseline, flush=True)


def trial(_, ids, overlay, *, task, probe):
    check(overlay == public.live.packed.ORIGINAL, "profile")

    def request(proc, key, pid, model):
        return row_long.measure(public.api, public.http.route, check, proc, key, pid, model, task, qk=True)

    def observe(data, profile, row):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            ),
            "engine fault",
        )
        plans, sweeps = public.prefill(data, profile, 16384)
        check(
            len(plans) == 1
            and plans[0][:4] == (1, 32765, 16384, 2048)
            and [n for _, n, _, _ in sweeps] == [16384, 16381],
            "PP path",
        )
        row_long.reconcile(data, row, check, reserve=0)
        return pack(data, profile, row)

    packet = public.drive(probe.work, overlay, 16384, request, observe, instrument=probe)
    probe.evaluate(*packet)


def main():
    work = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)
    verify(work)
    with tempfile.TemporaryDirectory(prefix="strata-demand-") as tmp:
        program = Path(tmp) / "component"
        flags = [
            IC + "/bin/icpx",
            "-O3",
            "-std=c++20",
            "-march=znver3",
            "-fp-model=precise",
            "-ffp-contract=off",
        ]
        print(command(flags + [SOURCE, "-o", program], tmp, env(), 120))
        record = program.stat().st_size, digest(program)
        print("bound binary", sys.argv[1], record, flush=True)
        probe = Bound(work, program, record)
        probe.verify()
        print(command([program], tmp, env(), 120), flush=True)
        probe.verify()

        def compare(run):
            for task in ("summary", "ja"):
                print("demand trace", task, flush=True)
                run(public.live.packed.ORIGINAL, test=trial, task=task, probe=probe)

        public.live.main(compare)
        probe.verify()


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("residency bound")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(2600)
        main()
        signal.alarm(0)
