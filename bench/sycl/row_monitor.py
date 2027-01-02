"""Observe serial cold inputs and TG. Never use as an adoption speed sample.

The sampler is from this fork's b83622ac57 row_int/mixed.py, with
the wider Eu/PCIe counter list of bf574bf4f8 q4_dflash2/gpu_probe.py.
"""

import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "row_pp"))
import dual_suite as suite
from dual_suite import public, row_long
import mixed
from run import ROOT, LOCK, check, git

SMI = Path("/usr/bin/xpu-smi")
SHA = "69f232bdabc7c786464103f5217d30ceea5b24a8a3cd11bdc116095b90cf0cc5"
BDF = "0000:05:00.0"
FIELDS = "utilization.gpu,utilization.compute,utilization.copy,memory.used,memory.read.bandwidth,memory.write.bandwidth,memory.bandwidth.utilization,pcie.rx.throughput.kbs,pcie.tx.throughput.kbs,clocks.current.graphics,temperature.memory,temperature.gpu,eu.active,eu.stall,eu.idle,power.draw".split(
    ","
)
REASON = "clocks.throttle.reason"
FIELDS += ["clocks.current.memory", REASON]
COUNT = 80
NS = 1_000_000_000


def identity():
    check(
        os.geteuid() != 0
        and SMI.stat().st_size == 1965472
        and hashlib.sha256(SMI.read_bytes()).hexdigest() == SHA,
        "unexpected user or sampler",
    )


def offset():
    a = time.monotonic_ns()
    epoch = time.time_ns()
    b = time.monotonic_ns()
    check(b - a < 20_000_000, "clock pairing latency")
    return epoch - (a + b) // 2


def parse(text, start, end, delta, count, fields=FIELDS):
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    check(len(rows) == count + 1 and rows[0][:2] == ["Timestamp", "DeviceId"], "sampling count")
    labels = rows[0][2:]
    check(len(set(labels)) == len(fields) and all(" " in s or s == REASON for s in labels), "units")
    check([field.split()[0] for field in labels] == fields, "metric order")
    values = []
    # Test the UTC time-of-day interpretation. Resolve the day relative to
    # launch and validate every point against the sampler lifetime.
    day = (start + delta) // (86400 * NS) * 86400 * NS
    previous = None
    for row in rows[1:]:
        check(len(row) == len(labels) + 2 and row[1] == "0", "device or columns")
        t = datetime.datetime.strptime(row[0], "%H:%M:%S.%f")
        stamp = day + ((t.hour * 60 + t.minute) * 60 + t.second) * NS + t.microsecond * 1000 - delta
        if stamp < start - NS:
            stamp += 86400 * NS
        check(start - NS <= stamp <= end + NS, "sample outside run")
        if previous is not None:
            check(0.75 * NS <= stamp - previous <= 2 * NS, "sample interval")
        previous = stamp
        data = []
        for label, item in zip(labels, row[2:], strict=True):
            if label.split()[0] == REASON:
                check(item.strip() and len(item) <= 128, "empty or invalid clock reason")
                data.append(None if item == "N/A" else item)
                continue
            value = None if item == "N/A" else float(item)
            if value is not None:
                check(math.isfinite(value) and value >= 0, (label, item))
                if "(%)" in label:
                    check(value <= 100, (label, item))
                if label.startswith("temperature.") and value == 0:
                    value = None
            data.append(value)
        values.append((stamp, data))
    return labels, values


def clock_probe():
    # A short independent device-only probe. Verify that UTC labels resolve
    # inside this command's lifetime before interpreting any callback samples.
    identity()
    delta = offset()
    start = time.monotonic_ns()
    p = subprocess.run(
        [SMI, "dump", "--device", "0", "--metrics", ",".join(FIELDS), "--interval", "1", "--number", "3"],
        timeout=18,
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "TZ": "UTC"},
        capture_output=True,
        text=True,
        check=True,
    )
    end = time.monotonic_ns()
    check(not p.stderr and abs(offset() - delta) < 50_000_000, "unstable reference clock")
    _, rows = parse(p.stdout, start, end, delta, 3)
    check(start - 10_000_000 <= rows[0][0] < rows[-1][0] <= end + 10_000_000, "timestamp basis unavailable")
    print("sample lag seconds", (rows[0][0] - start) / NS, (end - rows[-1][0]) / NS, flush=True)


def start_device(observed, count=COUNT):
    identity()
    (device,) = json.loads(subprocess.check_output([SMI, "discovery", "-j"], timeout=20))["device_list"]
    check(
        device["pci_bdf_address"] == BDF and device["device_id"] == 0 and "B570" in device["device_name"],
        "GPU",
    )
    if not observed:
        return None
    delta = offset()
    start = time.monotonic_ns()
    output = tempfile.TemporaryFile(mode="w+t")
    print("device", device["device_name"], device["pci_bdf_address"], SHA, flush=True)
    proc = subprocess.Popen(
        [
            SMI,
            "dump",
            "--device",
            "0",
            "--metrics",
            ",".join(FIELDS),
            "--interval",
            "1",
            "--number",
            str(count),
        ],
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "TZ": "UTC"},
        stdout=output,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc, start, delta, output


def sample_host(pid, *, pressure=False):
    # A schedstat CPU total cannot by itself locate a thread on CPU 0.
    # Sample affinity and last processor separately. Keep a process total to
    # include transient threads that can disappear between observations.
    start = time.monotonic_ns()
    proc = Path("/proc") / str(pid)
    faults, threads, _ = mixed.host_snapshot(pid)
    places = {}
    for name, (tid, *_) in threads.items():
        path = proc / "task" / tid
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        status = (path / "status").read_text()
        (allowed,) = re.findall(r"^Cpus_allowed_list:\s*(\S+)$", status, re.M)
        (v,) = re.findall(r"^voluntary_ctxt_switches:\s*(\d+)$", status, re.M)
        (nv,) = re.findall(r"^nonvoluntary_ctxt_switches:\s*(\d+)$", status, re.M)
        # starttime and processor are fields 22 and 39.
        places[name] = (
            int(fields[19]),
            int(fields[36]),
            allowed,
            int(v),
            int(nv),
            int(fields[11]) + int(fields[12]),
        )
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    used = (int(fields[11]), int(fields[12]))
    machine = {}
    for line in Path("/proc/stat").read_text().splitlines():
        label, *items = line.split()
        if re.fullmatch(r"cpu\d+", label):
            machine[int(label[3:])] = tuple(map(int, items[:8]))
    path = Path("/proc/sys/kernel/sched_schedstats")
    enabled = path.exists() and path.read_text().strip() == "1"
    # System pressure is clocked independently of the process counters.
    # These cumulative microseconds describe system-wide stalls.
    # The six process threads have separate scheduler counters.
    extra = {}
    if pressure:
        for resource in ("cpu", "io", "memory"):
            for line in Path("/proc/pressure", resource).read_text().splitlines():
                name, *_, total = line.split()
                if name == "some" or (name == "full" and resource != "cpu"):
                    check(total.startswith("total="), "pressure units")
                    extra[resource + "_" + name] = int(total.split("=")[1])
        for line in Path("/proc/vmstat").read_text().splitlines():
            label, value = line.split()
            if label in ("pswpin", "pswpout", "pgmajfault"):
                extra[label] = int(value)
        check(len(extra) == 8, "pressure snapshot")
    base = (faults, threads, time.monotonic_ns() - start, places, used, machine, enabled)
    return (*base, extra) if pressure else base


def cpu_report(label, a, b, seconds):
    faults = [y - x for x, y in zip(a[0], b[0], strict=True)]
    check(min(faults) >= 0 and a[2] + b[2] < seconds * 1e7, "process faults or read cost")
    print("host", label, *faults, a[2], b[2], flush=True)
    if len(a) == 8 or len(b) == 8:
        check(len(a) == len(b), "pressure observer")
        check(a[7].keys() == b[7].keys() and all(b[7][k] >= v for k, v in a[7].items()), "stall counters")
        print("stalls", label, {k: b[7][k] - v for k, v in a[7].items()}, flush=True)
    sched = a[6] and b[6]
    hz = os.sysconf("SC_CLK_TCK")
    check(
        hz > 0 and a[5].keys() == b[5].keys() and all(y >= x for x, y in zip(a[4], b[4], strict=True)),
        "process counters",
    )
    total = (sum(b[4]) - sum(a[4])) / hz
    recorded = 0.0
    delay = 0.0
    # A positive residual may include uninterruptible waits and sampling
    # error. It is not a direct measure of intentional worker sleep.
    check(len(a[1]) == len(b[1]) == 6, "worker set")
    for k, old in sorted(a[3].items()):
        new = b[3][k]
        check(old[0] == new[0] and new[3] >= old[3] and new[4] >= old[4], "thread reused")
        prev, cur = a[1][k], b[1][k]
        check(
            prev[0] == cur[0]
            and new[5] >= old[5]
            and all(y >= x for x, y in zip(prev[1:], cur[1:], strict=True)),
            "thread counters",
        )
        runtime = (cur[1] - prev[1]) / NS
        runtime_ticks = (new[5] - old[5]) / hz
        queued = (b[1][k][2] - a[1][k][2]) / NS
        check(
            abs(runtime - runtime_ticks) <= 0.04 + (a[2] + b[2]) / NS,
            ("thread clock disagreement", k, runtime, runtime_ticks),
        )
        recorded += runtime
        delay += queued
        print(
            "thread seconds",
            label,
            k,
            runtime,
            runtime_ticks,
            cur[3] - prev[3],
            queued if sched else None,
            seconds - runtime - queued if sched else None,
            flush=True,
        )
        print(
            "placement",
            label,
            k,
            cur[0],
            old[0],
            old[1],
            old[2],
            new[1],
            new[2],
            new[3] - old[3],
            new[4] - old[4],
            flush=True,
        )
    print("CPU seconds", label, seconds, total, recorded, total - recorded, a[4], b[4], hz, flush=True)
    print(
        "six threads",
        label,
        recorded,
        delay if sched else None,
        6 * seconds - recorded - delay if sched else None,
        "sched_schedstats",
        a[6],
        b[6],
        flush=True,
    )
    for cpu, c0 in sorted(a[5].items()):
        dt = [last - first for first, last in zip(c0, b[5][cpu], strict=True)]
        # iowait can regress. Preserve the raw tick deltas.
        check(len(dt) == 8 and sum(dt) > 0, "cpu counters")
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        sibling = path.read_text().strip() if path.exists() else None
        print("system ticks", label, hz, cpu, sibling, *dt, flush=True)


def finish(device, marks, count=COUNT):
    proc, start, delta, output = device
    limit = count + 50 if count == COUNT else 2 * count + 30
    _, err = proc.communicate(timeout=max(1, limit - (time.monotonic_ns() - start) / NS))
    end = time.monotonic_ns()
    identity()
    check(
        proc.returncode == 0 and not err and abs(offset() - delta) <= 50_000_000,
        ("sampler execution", proc.returncode, err[:384]),
    )
    output.seek(0)
    text = output.read(262145)
    check(len(text) <= 262144, "sample growth")
    labels, values = parse(text, start, end, delta, count)
    print("metrics", labels, round((end - start) / NS, 3), flush=True)
    # Windows are derived from the observed client first nonempty delta.
    # Exclude the boundary seconds and require the previous tick in range.
    for (name, a, s), (phase, b, t) in zip(marks, marks[1:]):
        sec = (b - a) / NS
        label = "pp" if phase == "first" else "tg"
        if len(s) == 8:
            label = "client_until_first" if phase == "first" else "client_after_first"
        cpu_report(label, s, t, sec)
        selected = [v for (prev, _), (now, v) in zip(values, values[1:]) if a + NS < prev < now < b - NS]
        check(len(selected) >= 5 and values[0][0] < a and values[-1][0] >= b - NS, "phase coverage")
        for j, field in enumerate(FIELDS):
            col = [v[j] for v in selected if v[j] is not None]
            summary = None
            if col:
                summary = (
                    sorted(set(col)) if field == REASON else (min(col), statistics.median(col), max(col))
                )
            print("GPU", phase, field, len(col), len(selected), summary, flush=True)
        # Compute read+write from the same samples, never by adding peaks.
        r, w = map(FIELDS.index, ("memory.read.bandwidth", "memory.write.bandwidth"))
        both = [v[r] + v[w] for v in selected if v[r] is not None and v[w] is not None]
        if both:
            print("total BW", phase, len(both), min(both), statistics.median(both), max(both), flush=True)
        counters = tuple(map(FIELDS.index, ("eu.active", "eu.stall", "eu.idle")))
        eu = [sum(v[j] for j in counters) for v in selected if all(v[j] is not None for j in counters)]
        print("EU triplets", phase, len(eu), sum(abs(x - 100) > 1 for x in eu), flush=True)


def verify():
    identity()
    suite.verify_clients()
    for path in (Path(__file__), Path(row_long.__file__), Path(mixed.__file__)):
        path = path.resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))), path)


def trial(_, ids, overlay, *, task, observed, work, instrument=None, count=COUNT, summary_decode=False):
    verify()

    def request(proc, key, pid, model):
        before = suite.load_counters(pid) if instrument is None else None
        device = start_device(observed, count)
        marks = []

        def sample(label, stamp):
            marks.append((label, round(stamp * NS), sample_host(pid, pressure=instrument is not None)))

        try:
            # Match time to first request. Keep the sampler idle margin on
            # both arms, including when no device command is running.
            time.sleep(2.2)
            if observed:
                check(device[0].poll() is None, "sampler startup")
            if instrument is not None:
                before = suite.load_counters(pid)
            row = row_long.measure(
                public.api,
                public.http.route,
                check,
                proc,
                key,
                pid,
                model,
                task,
                qk=True,
                boundary=sample if observed else None,
                on_error=None if instrument is None else lambda e: instrument.report_error(e, key),
            )
            if observed:
                check([mark[0] for mark in marks] == ["start", "first", "done"], "client observations")
                lead, rest = [(b[1] - a[1]) / 1e6 for a, b in zip(marks, marks[1:])]
                print("observed ms", lead, rest, flush=True)
                check(
                    abs(row["prompt_ms"] - lead) < 1000 and abs(row["decode_ms"] - rest) < 1000,
                    "transition uncertainty",
                )
            suite.pressure(before, suite.load_counters(pid))
            if observed:
                finish(device, marks, count)
            return row
        except Exception:
            if instrument is not None:
                try:
                    instrument.failed_request(key)
                except Exception as err:
                    print("request evidence unavailable", type(err).__name__, flush=True)
            raise
        finally:
            if device:
                sampler, _, _, output = device
                if sampler.poll() is None:
                    sampler.terminate()
                    try:
                        sampler.wait(8)
                    except subprocess.TimeoutExpired:
                        sampler.kill()
                        sampler.wait(8)
                output.close()

    def review(data, profile, row):
        lengths = getattr(instrument, "pp_lengths", (16384, 16381))
        check(lengths in ((16384, 16381), (32765,)), "cold PP shape")
        plans, sweeps = public.prefill(data, profile, lengths[0])
        check(len(plans) == 1 and tuple(n for _, n, _, _ in sweeps) == lengths, "cold windows")
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            ),
            "engine fault",
        )
        native = re.findall(rb"^ROWPROCESS .+$", data, re.M)
        check(
            len(native) == 5
            and [v.split()[1] for v in native] == [b"pp", b"refill", b"gap", b"tg", b"read_ns"],
            "single CPU receipt",
        )
        print("engine", [v.split(None, 1)[1] for v in native], flush=True)
        if instrument is not None:
            instrument.evidence(data)
        row_long.reconcile(data, row, check, reserve=0)
        if summary_decode:
            check(task == "summary" and observed and instrument is not None, "decode observer")
            row_long.decode_report(data, row, check, subchunk=True)
        return row["prompt_ms"], row["decode_ms"]

    stats = public.drive(work, overlay, 16384, request, review, instrument=instrument,
                         kv_summary=summary_decode)
    verify()
    return stats


def main():
    work = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)

    def sessions(run):
        verify()
        clock_probe()
        for task in ("summary", "ja"):
            times = []
            for observe in (0, 1, 1, 0):
                print("interior", task, observe, flush=True)
                times.append(
                    run(public.live.packed.ORIGINAL, test=trial, task=task, observed=observe, work=work)
                )
            for stage, values in zip(("PP", "TG"), zip(*times)):
                a, b, c, d = values
                ratio = (b + c) / (a + d)
                stable = max(a, d) / min(a, d) <= 1.05
                print(
                    "overhead",
                    task,
                    stage,
                    values,
                    ratio,
                    "eligible",
                    stable and 0.95 <= ratio <= 1.05,
                    flush=True,
                )

    public.live.main(sessions)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("interior counter diagnostic")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(3900)
        main()
        signal.alarm(0)
