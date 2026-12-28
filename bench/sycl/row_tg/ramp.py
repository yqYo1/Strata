"""Replay conditional TG cache admission against exact, first-use 1M route records."""

from array import array
import fcntl
import hashlib
import itertools
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demand
from demand import ROOT, LOCK, IC, env, command, check, digest, git, public, row_long

SOURCE = HERE / "ramp.cpp"
REFERENCE = {
    "summary": "b5244cb9e6f396f8bcd88981be3a969c71f479b6c2edeb2536ed204d25df44ad",
    "ja": "3e30fb7b2eea69cb7a9d0d2d0b7809f9b5a6affcc133ca681e92659421b96587",
}
ARMS = tuple(itertools.product((0, 1), (0, 2, 3, 4), (0, 1, 2)))


def inputs(work):
    demand.verify(work)
    for p in Path(__file__).resolve(), SOURCE:
        check(p.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(p.relative_to(ROOT))), p.name)


def prefix(data):
    # Only the three verification rows reach the expert dispatcher's
    # usage array before TG. Their traffic is never charged to TG.
    prior = array("i", [0]) * demand.N
    matches = re.finditer(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", data, re.M)
    for l in range(40):
        layer, width, items = next(matches).groups()
        check(int(layer) == l and int(width) == 3 and len(items.split()) == 24, "PP routes")
        for item in items.split():
            prior[l * 256 + (int(item, 16) & 255)] += 1
    return prior.tobytes()


def analyze(output, counts, traffic):
    n, epochs, hits, miss, jobs, passes, moves, applied, h2d = counts
    stops = (16, 64, 128, 256, n)
    rows = {}
    check(n > 256 and n % 4 and epochs == 1 + n // 4 and applied == moves, "exchanges")
    for line in output.splitlines():
        name, *cols = line.split()
        check(name == b"replay" and len(cols) == 15, "record")
        a, b, c, w, *vals = map(int, cols)
        arm = a, b, c
        check(arm in ARMS and w in stops and (arm, w) not in rows, "replay index")
        h, m, j, p, host, x, y, bus, r, s, peak = vals
        if arm != ARMS[0]:
            check(h + m == sum(rows[ARMS[0], w][:2]), "traversed rows")
        check(
            320 * w <= h + m <= 2560 * w
            and (h + m) % 320 == 0
            and m >= p >= j > 0
            and 0 < r <= j
            and 0 <= s <= r
            and y == x
            and 0 <= x <= peak * (w // 4)
            and peak <= (48 if b else 16),
            "work conservation",
        )
        for size, num in ((host, p), (bus, x)):
            check(
                1677312 * num <= size <= 1939456 * num and (size - 1677312 * num) % 262144 == 0, "strides"
            )
        rows[arm, w] = vals
    check(
        len(rows) == len(ARMS) * len(stops)
        and rows[ARMS[0], n][:8] == [hits, miss, jobs, passes, traffic, moves, applied, h2d],
        "full reference",
    )
    return rows


class Replay(demand.Bound):
    def verify(self):
        inputs(self.work)
        check((self.program.stat().st_size, digest(self.program)) == self.identity, "replay executable")

    def run(self, prior, packet, counts, payload):
        self.verify()
        proc = subprocess.run(
            [self.program],
            cwd=self.program.parent,
            env=env(),
            input=prior + packet,
            capture_output=True,
            timeout=180,
        )
        self.verify()
        check(
            proc.returncode == 0 and not proc.stderr and len(proc.stdout) < 65536,
            ("replay", proc.returncode, proc.stderr[-320:]),
        )
        return analyze(proc.stdout, counts, payload)


def trial(_, ids, overlay, *, task, probe):
    check(overlay == public.live.packed.ORIGINAL, "profile")

    def request(proc, key, pid, model):
        before = demand.suite.load_counters(pid)
        row = row_long.measure(public.api, public.http.route, check, proc, key, pid, model, task, qk=True)
        demand.suite.pressure(before, demand.suite.load_counters(pid))
        return row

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
        packet, counts, traffic = demand.pack(data, profile, row)
        prior = prefix(data)
        check(hashlib.sha256(packet).hexdigest() == REFERENCE[task], "live route and swap drift")
        print("seed", task, hashlib.sha256(prior).hexdigest(), flush=True)
        return prior, packet, counts, traffic

    launch = public.drive(probe.work, overlay, 16384, request, observe, instrument=probe)
    result = probe.run(*launch)
    for (arm, w), vals in result.items():
        print("observed", task, *arm, w, *vals, flush=True)
    return result


def summarize(tasks):
    # Synthetic roofline charges. Report the direct byte counts as well.
    for arm in ARMS[1:]:
        ok = True
        for task, rows in tasks.items():
            last = max(n for a, n in rows if a == arm)
            deltas = []
            for n in (16, 64, 128, 256, last):
                v = rows[arm, n]
                r = rows[ARMS[0], n]
                volume = v[4] - r[4]
                bus = v[7] - r[7]
                deltas.append((volume, bus, volume + 8 * bus, v[2] - r[2], v[8] - r[8]))
            print("change", task, arm, deltas, flush=True)
            vol, bus, price, jobs, rounds = deltas[-1]
            ok &= max(vol, price) < 0 and jobs <= 0 and rounds <= 0
        print("eligible", arm, ok, flush=True)


def main():
    work = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)
    inputs(work)
    with tempfile.TemporaryDirectory(prefix="strata-tg-ramp-") as tmp:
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
        print("replay binary", sys.argv[1], record, flush=True)
        probe = Replay(work, program, record)
        probe.verify()

        def compare(run):
            tasks = {}
            for task in REFERENCE:
                tasks[task] = run(public.live.packed.ORIGINAL, test=trial, task=task, probe=probe)
            summarize(tasks)

        public.live.main(compare)
        probe.verify()


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("replay deadline")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(2600)
        main()
        signal.alarm(0)
