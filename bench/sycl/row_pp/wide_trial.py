"""Dynamic PP admission, STOP before publication and real API handoff."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wide_build as build
import mid_trial as mid
import dual_suite as suite
from dual_suite import public, row_long, LOCK, ROOT, git, check
from pp_link import CAPACITY
from mid_trial import cold, live, turns, ColdProfile

REVISION = "a7df6c67d28dc1a4e23141eb8827de33a2212063"
PRODUCTS = {
    "generate.cpp": [1041383, "9e2d3ca5340b98abbbb3a4967473669241aba4fd701aa0102b0ab61813bba986"],
    "generate.o": [2434880, "ce1960e35708dd4e78634c2f20ac1f81ac534ec679c2b406c818e6681c121519"],
    "prefill.cpp": [521880, "bc9476ec5874f7aeb172f7e3b142d42e7e9fb50c15f7ef10b2420f3a26f2e950"],
    "prefill.o": [1457160, "660001637f1252738d7eb6c0b370105ee156075a46f3c0369001fa27a8df4980"],
    "strata": [167985800, "7acae7f18c17f9db53a067cf1b7e384ae5cb0208defbc2b0c8f02fbf9bd89f1f"],
}


class Window:
    def __init__(self, mode):
        self.work = Path(os.environ["STRATA_ROW_WIDE"]).resolve(strict=True)
        check(mode in (0, 2) and self.work not in (CAPACITY, build.BASE), "wide probe")
        self.mode = mode

    def verify(self):
        for name in (__file__, mid.__file__, cold.__file__, turns.__file__, suite.__file__):
            path = Path(name).resolve()
            check(
                path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
                "wide controller",
            )
        build.identity(self.work, REVISION, PRODUCTS)

    def activate(self, args, child):
        check(
            {k: v for k, v in child.items() if k.startswith("STRATA_ROW_PP_")}
            == {"STRATA_ROW_PP_ARENA": "1", "STRATA_ROW_PP_BRIDGE": "1", "STRATA_ROW_PP_BCS": "2"}
            and not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay"))
            and args[args.index("--pcie-frac") + 1] == "0"
            and args[args.index("--adapt-async") + 1] == "0"
            and child["STRATA_ROW_POOL"] == "4"
            and child["STRATA_SH_STREAM"] == "0",
            "fixed policy",
        )
        self.verify()
        child.update(STRATA_QWEN4_LM_MAX_W="32768", STRATA_ROW_PP_MID=str(self.mode))
        args[0] = self.work / "strata"

    def configure(self, args, child):
        check(args[0] == CAPACITY / "strata", "wrong API reference")
        self.activate(args, child)


def stop_after_layers(session, wire):
    lines, mark = session.read(b"MIDPOINT", wire)
    check(
        mark == [b"MIDPOINT", b"41"] and not any(s.startswith((b"T ", b"PP ")) for s in lines),
        "pre-publish signal",
    )
    rest, _ = session.read(b"ROWEND", "STOP")
    data = session.frame()
    (done,) = [line.split() for line in rest if line.startswith(b"DONE ")]
    check(
        data.count(b"ROWMIDCANCEL 41\n") == 1
        and b"ROWMID " not in data
        and b"ROWWIDE 32764 1 32764 2048\n" in data
        and not any(s.startswith((b"T ", b"PP ")) for s in rest)
        and rest[-1].split() == done
        and done[5] == b"cancel"
        and int(done[8]) == int(done[14]) == int(done[1]) == 0,
        "cancel after drain",
    )
    slots = live.numbers(data, rb"^Q4 prefill calls=1 .* slots=(\d+) capacity=\d+ refilled=(\d+)$")
    check(slots == [(1511, 1511)], "cancel slot ownership")
    check(data.count(b"ROWCOPY checked=19524485120\n") == 1, "all layers before drain")
    print("stopped before publication", slots, flush=True)


def direct(_, ids, overlay, *, action):
    check(
        overlay == live.packed.ORIGINAL and action in ("base", "limit", "stop", "publish"), "smoke controls"
    )
    select = Window(0 if action == "base" else 2)
    args, child = cold.arguments(CAPACITY, True)
    select.activate(args, child)
    if action == "limit":
        child["STRATA_QWEN4_LM_MAX_W"] = "16384"
    if action == "stop":
        child["STRATA_ROW_PP_DRAIN_INTERRUPT"] = "1"
    print("diagnostic", action, flush=True)
    profile = ColdProfile(live.PROFILE)
    wire = cold.request()
    with live.worker(args, child) as (session, boot):
        public.boot(boot, profile)
        if action == "stop":
            stop_after_layers(session, wire)
        if action == "limit":
            _, data, _ = cold.cold(session, wire, profile, True, (16384, 16380))
            check(
                data.count(b"ROWWIDE 32764 0 16384 2048\n") == 1 and b"ROWMID " not in data,
                "capped PP fallback",
            )
        if action == "publish":
            mid.after_publication(session, wire, profile)
        result = mid.branch(session, wire, 0 if action in ("base", "stop") else mid.MID)
    select.verify()
    return result


def trial(_, ids, overlay, *, task, mode):
    check(overlay == live.packed.ORIGINAL, "reference row-v1")
    select = Window(mode)
    suite.verify_clients()

    def request(proc, key, pid, model):
        before = suite.load_counters(pid)
        row = row_long.measure(public.api, public.http.route, check, proc, key, pid, model, task, qk=True)
        suite.pressure(before, suite.load_counters(pid))
        return row

    def review(data, profile, row):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            ),
            "engine fault",
        )
        plans, parts = public.prefill(data, profile, 32768)
        check(
            len(plans) == 1
            and plans[0][:4] == (1, 32765, 32765 if mode else 16384, 2048)
            and [n for _, n, _, _ in parts] == ([32765] if mode else [16384, 16381]),
            "PP dispatch",
        )
        check(
            re.findall(rb"^ROWWIDE (.*)$", data, re.M) == ([b"32765 1 32765 2048"] if mode else []), "width"
        )
        mid.witness(data, mode)
        if mode:
            moved(data, 0)
        row_long.reconcile(data, row, check, reserve=0)
        pp, tg = row["prompt_ms"], row["decode_ms"]
        check(min(pp, tg) >= 1000, "short phase")
        print(
            "rate",
            task,
            mode,
            plans[0],
            row["prompt_read"] * 1000 / pp,
            row["engine_generated"] * 1000 / tg,
            flush=True,
        )
        return pp, tg

    result = public.drive(CAPACITY, overlay, 32768, request, review, instrument=select)
    suite.verify_clients()
    return result


TAGS = "rest recurrence attention routes upload_wait experts".split()
CPU_PARTS = "outside download wait grouping begin dispatch drain".split()


def check_clocks(data, widths, elapsed):
    lines = re.findall(rb"^ROWPPWINDOW (.*)$", data, re.M)
    cpu_lines = re.findall(rb"^ROWPPCPU (.*)$", data, re.M)
    check(len(cpu_lines) == len(widths), "CPU report coverage")
    check(len(lines) == len(widths), "window clocks")
    cursor = 0
    region = {tag: 0 for tag in TAGS}
    span = 0
    for line, host_line, width in zip(lines, cpu_lines, widths, strict=True):
        o, n, done, cal, duration, host, *terms = line.split()
        start, count, events, controls, total, wall = map(int, (o, n, done, cal, duration, host))
        check((start, count) == (cursor, width), "window position")
        cursor += width
        tc = (width + 2047) // 2048
        q = 10 * tc
        g = 30 * (tc // 8)
        check(tc in (8, 16), "sampling period")
        expected = [41 + g + q, g, q, 40, 40, 40]
        pairs = [tuple(map(int, gap.split(b"/"))) for gap in terms]
        check(
            len(pairs) == len(TAGS) and [k for k, _ in pairs] == expected and events == 33 + sum(expected),
            ("window clock coverage", events, pairs),
        )
        check(
            min(d for _, d in pairs) >= 0
            and sum(d for _, d in pairs) == total
            and min(total, wall) > 0
            and controls > 0,
            "duration",
        )
        for tag, (_, ns) in zip(TAGS, pairs, strict=True):
            region[tag] += ns
        span += wall
        print(
            "queue window",
            start,
            count,
            events,
            controls,
            total,
            wall,
            "control ratio",
            controls * sum(expected) / 32 / total,
            "residual ms",
            (wall - total) / 1e6,
            flush=True,
        )
        print("device intervals ns", *[d for _, d in pairs], flush=True)
        origin, probe, *stats = host_line.split()
        costs = [tuple(map(int, term.split(b"/"))) for term in stats]
        check(
            int(origin) == start
            and int(probe) > 0
            and [calls for calls, _, _ in costs] == [41, 40, 40, 40, 40, 40, 1]
            and all(0 < cpu <= wall_ns + 1000000 for _, wall_ns, cpu in costs),
            ("host coverage", host_line),
        )
        elapsed_host = sum(t for _, t, _ in costs)
        print(
            "host intervals",
            int(origin),
            int(probe),
            wall - elapsed_host,
            *(v.decode() for v in stats),
            flush=True,
        )
    check(not widths or span <= elapsed * 1000 + 2000000, "wall bracket")
    if widths:
        print("sweep wall ms", span / 1e6, "outside ms", elapsed / 1000 - span / 1e6, flush=True)
        print("regions ms", *(f"{k}={v / 1e6:.6f}" for k, v in region.items()), flush=True)


def timeline(_, ids, overlay, *, mode, on):
    check(overlay == live.packed.ORIGINAL, "queue profile format")
    select = Window(mode)
    args, child = cold.arguments(CAPACITY, False)
    select.activate(args, child)
    check("STRATA_ROW_WINDOW_CLOCK" not in child, "inherited clock")
    if on:
        child["STRATA_ROW_WINDOW_CLOCK"] = "1"
    profile = ColdProfile(live.PROFILE)
    print("queue clocks", mode, on, flush=True)
    with live.worker(args, child) as (session, boot):
        public.boot(boot, profile)
        widths = (32764,) if mode else (16384, 16380)
        _, data, elapsed = cold.cold(session, cold.request(), profile, False, widths)
        mid.witness(data, mode)
        if mode:
            moved(data, 0)
        check_clocks(data, widths if on else (), elapsed)
    select.verify()
    return elapsed


def waiting(_, ids, overlay, *, mode, on, audit):
    check(overlay == live.packed.ORIGINAL, "pause model")
    select = Window(mode)
    args, child = cold.arguments(CAPACITY, audit)
    select.activate(args, child)
    check(
        not {"STRATA_ROW_ROUTE_PAUSE", "STRATA_ROW_WINDOW_CLOCK", "STRATA_ROW_SPANS"}.intersection(child),
        "unexpected wait control",
    )
    if on:
        child["STRATA_ROW_ROUTE_PAUSE"] = "1"
    profile = ColdProfile(live.PROFILE)
    print("waiting", mode, on, audit, flush=True)
    widths = (32764,) if mode else (16384, 16380)
    with live.worker(args, child) as (session, boot):
        public.boot(boot, profile)
        target, data, elapsed = cold.cold(session, cold.request(), profile, audit, widths)
        mid.witness(data, mode)
        if mode:
            moved(data, 0)
        rows = live.numbers(data, rb"^ROWROUTEPAUSE (\d+) (\d+) (\d+) (\d+) (\d+)$")
        print("pauses", rows, flush=True)
        check(data.count(b"ROWROUTEPAUSE ") == len(rows) == on * len(widths), "pause coverage")
        check(b"ROWPPWINDOW " not in data and b"ROWPPCPU " not in data, "unexpected queue clocks")
        if on:
            check(
                [x[0] for x in rows] == [0, 16384][: len(widths)]
                and all(
                    k == 40 and e == 0 and n > 0 and 0 < ns < elapsed * 1000 for _, k, e, n, ns in rows
                ),
                "route pause timeout or shape",
            )
        phases = live.numbers(data, rb"^ROWPROCESS (?:pp|refill|gap|tg) (\d+) (\d+) (\d+) (\d+) (\d+)$")
        times = elapsed, sum(sum(z[1:3]) for z in phases[:2]), phases[3][0]
    select.verify()
    return target if audit else times


def pause(run):
    model = live.packed.ORIGINAL
    for m in (0, 2):
        reference = run(model, test=waiting, mode=m, on=0, audit=True)
        check(run(model, test=waiting, mode=m, on=1, audit=True) == reference, "pause altered state")
    order = [(0, 0), (0, 1), (2, 1), (2, 0)]
    times = {p: [] for p in order}
    for m, on in order + order[::-1]:
        times[m, on].append(run(model, test=waiting, mode=m, on=on, audit=False))
    for m in (0, 2):
        shifts = [
            tuple(x / y for x, y in zip(a, b, strict=True))
            for a, b in zip(times[m, 1], times[m, 0], strict=True)
        ]
        print(
            "pause ratios",
            m,
            shifts,
            all(wall <= 1.01 and cpu <= 0.75 for wall, cpu, _ in shifts),
            all(wall < 1 for wall, _, _ in shifts),
            flush=True,
        )


def attribute(run):
    measurements = {(m, on): [] for m in (0, 2) for on in (0, 1)}
    seq = [(0, 0), (0, 1), (2, 1), (2, 0)]
    for m, on in seq + seq[::-1]:
        elapsed = run(live.packed.ORIGINAL, test=timeline, mode=m, on=on)
        measurements[m, on].append(elapsed)
    for m in (0, 2):
        shifts = [a / b - 1 for a, b in zip(measurements[m, 1], measurements[m, 0], strict=True)]
        print("PP observer shifts", m, shifts, flush=True)


def moved(frame, pin, *, timed=False):
    check(
        live.numbers(frame, rb"^ROWPIN (\d+) (\d+) (\d+)$") == [(pin, 61, 66179112)],
        "checkpoint copy extent",
    )
    rows = re.findall(rb"^ROWTRANSFER (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)$", frame, re.M)
    if not timed:
        check(not rows, "unexpected transfer observers")
        return
    check(
        [r[0] for r in rows] == [b"page", b"issue", b"drain", b"scatter"]
        and [int(r[1]) for r in rows] == [1, 61, 1, 1]
        and min(int(r[2]) for r in rows) > 0,
        "D2H coverage",
    )
    print("transfer regions", [[int(v) for v in r[1:]] for r in rows], flush=True)


def transfers(_, ids, overlay, *, pin, action):
    check(overlay == live.packed.ORIGINAL and action in ("audit", "cancel", "meter", "clean"), "transport")
    audit = action in ("audit", "cancel")
    select = Window(2)
    args, child = cold.arguments(CAPACITY, audit)
    select.activate(args, child)
    child["STRATA_ROW_PP_PIN"] = str(pin)
    if action == "meter":
        child["STRATA_ROW_TRANSFER_CLOCK"] = "1"
    if action == "cancel":
        child["STRATA_ROW_PP_MID_INTERRUPT"] = "1"
    profile = ColdProfile(live.PROFILE)
    wire = cold.request()
    print("transport", action, pin, flush=True)
    with os.fdopen(os.memfd_create("pp-transfer"), "w+b") as dump:
        if audit:
            child["STRATA_ROW_PP_MID_FD"] = str(dump.fileno())
        with live.worker(args, child, (dump.fileno(),) if audit else ()) as (session, boot):
            public.boot(boot, profile)
            if action == "cancel":
                mid.interrupt(session, wire)
                value = mid.branch(session, wire, 0)
            else:
                target, data, elapsed = cold.cold(session, wire, profile, audit, (32764,))
                mid.witness(data, 2)
                moved(data, pin, timed=action == "meter")
                value = (target, mid.branch(session, wire, mid.MID)) if audit else elapsed
        if action == "audit":
            check(dump.tell() == 66179112, "checkpoint length")
            dump.seek(0)
            sha = hashlib.sha256(dump.read()).hexdigest()
            print("transferred checkpoint", sha, flush=True)
            check(
                sha == "9bc2feaed2963aa3be6a3676642f7f34856ed85ed411ef487a7cbaf63f7c5555",
                "checkpoint bytes",
            )
        else:
            check(dump.tell() == 0, "unexpected saved state")
    select.verify()
    return value


def edge(_, ids, overlay, *, mode, two):
    check(overlay == live.packed.ORIGINAL, "physical input")
    select = Window(mode)
    args, child = cold.arguments(CAPACITY, True)
    select.activate(args, child)
    profile = ColdProfile(live.PROFILE)
    original = list(map(int, cold.request().split()[-1].split(",")))
    # Retain the final turn marker. In the second case append known rows
    # to that turn so that read_part executes again within this request.
    if two:
        prompt = original[:-4] + [50017] * 4092 + original[-4:]
        reads = [b"0 32764 layer", b"32764 36860 layer"]
    else:
        prompt = original[:-5] + [50018] * 4 + original[-5:]
        reads = [b"0 32768 layer", b"32768 32772 verify"]
    n = 32764 if two else 32768
    print("boundary", mode, two, len(prompt), flush=True)
    with live.worker(args, child) as (session, boot):
        public.boot(boot, profile)
        value, frame = turns.generation(session, prompt, 0, 1)
        observed = re.findall(rb"^ROWREAD (.*)$", frame, re.M)
        check(observed == reads, ("prompt segments", observed))
        mid.witness(frame, mode)
        if mode:
            moved(frame, 0)
        widths = ([n] if mode else [16384, n - 16384]) + ([4096] if two else [])
        qsa = live.numbers(frame, rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
        check(qsa == [(5, w, 10 * w, 10 * w) for w in widths], ("checkpoint coverage", qsa))
        check(frame.count(b"ROWCOPY checked=19524485120\n") == len(widths), "all segments")
        limits = live.numbers(frame, rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
        check(len(limits) == 1 + two, "relayout")
        for record, w in zip(limits, [widths[0]] + ([4096] if two else []), strict=True):
            first, end, slots, room, need = record
            check(
                0 < first < end == slots == 2018
                and profile.offset[end] - profile.offset[first] == room
                and room >= need == cold.window_bytes(w)[0],
                "segment loan bytes",
            )
        print("segments", observed, widths, limits, flush=True)
    select.verify()
    return value


def smoke(run):
    original = live.packed.ORIGINAL
    ref = run(original, test=direct, action="base")
    for action in ("limit", "stop", "publish"):
        check(run(original, test=direct, action=action) == ref, "prefix parity")
    state = None
    for pin in (0, 1):
        target, reused = run(original, test=transfers, pin=pin, action="audit")
        check(reused == ref and (not pin or state == target), "PP transport or branch")
        state = target
    check(run(original, test=transfers, pin=1, action="cancel") == ref, "cancelled host loan")
    for two in (False, True):
        oracle = run(original, test=edge, mode=0, two=two)
        check(run(original, test=edge, mode=2, two=two) == oracle, "boundary state")


def host(run):
    for scope, order in (("meter", (0, 1)), ("clean", (0, 1, 1, 0))):
        rows = [[], []]
        for pin in order:
            rows[pin].append(run(live.packed.ORIGINAL, test=transfers, pin=pin, action=scope))
        delta = [b - a for a, b in zip(*rows, strict=True)]
        print("storage us", scope, rows, delta, all(v < 0 for v in delta), flush=True)


def http(run):
    records = {"summary": {0: [], 2: []}, "ja": {0: [], 2: []}}
    for index, mode in enumerate((0, 2, 2, 0)):
        for task in ("summary", "ja") if index in (0, 2) else ("ja", "summary"):
            print("server", index, mode, task, flush=True)
            timing = run(live.packed.ORIGINAL, test=trial, task=task, mode=mode)
            records[task][mode].append(timing)
    for task, h in records.items():
        print("milliseconds", task, h, flush=True)
        for phase in (0, 1):
            changes = [a[phase] - b[phase] for a, b in zip(h[2], h[0], strict=True)]
            print("phase delta", phase, changes, all(t < 0 for t in changes), flush=True)


def main():
    stage = os.environ["STRATA_ROW_WIDE_TEST"]
    check(REVISION and PRODUCTS and stage in ("smoke", "host", "http", "queue", "pause"), "wide stage")
    print("stage", stage, flush=True)
    live.main(dict(smoke=smoke, host=host, http=http, queue=attribute, pause=pause)[stage])


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("PP extension")

    os.umask(0o077)
    with LOCK.open("r") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(10000)
        main()
        signal.alarm(0)
