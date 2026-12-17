"""Bounded, external B570 telemetry for the standard Unbound code request."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
import datetime
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time

from compare import process
from screen import PYTHON, STATE, admit, check_journal, digest, git, processes, require

SMI = Path("/usr/bin/xpu-smi")
SHA = "69f232bdabc7c786464103f5217d30ceea5b24a8a3cd11bdc116095b90cf0cc5"
BDF = "0000:05:00.0"
FIELDS = "utilization.gpu,utilization.compute,utilization.copy,memory.used,memory.read.bandwidth,memory.write.bandwidth,memory.bandwidth.utilization,pcie.rx.throughput.kbs,pcie.tx.throughput.kbs,clocks.current.graphics,temperature.memory,temperature.gpu,eu.active,eu.stall,eu.idle,power.draw".split(",")
LEAN = "utilization.gpu,utilization.compute,utilization.copy,memory.used,clocks.current.graphics,temperature.memory".split(",")
REASON = "clocks.throttle.reason"
EXTENDED = FIELDS + ["clocks.current.memory", "clocks.requested.graphics",
                     "power.draw.memory.instant", "power.draw.instant", REASON]
COUNT = 120
NS = 1_000_000_000


def identity():
    require(os.geteuid() != 0 and SMI.stat().st_size == 1965472 and digest(SMI) == SHA,
            "unexpected user or sampler")


def offset():
    a = time.monotonic_ns()
    epoch = time.time_ns()
    b = time.monotonic_ns()
    require(b - a < 20_000_000, "clock pairing latency")
    return epoch - (a + b) // 2


def parse(text, start, end, delta, count, fields=FIELDS):
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    require(len(rows) == count + 1 and rows[0][:2] == ["Timestamp", "DeviceId"], "sampling count")
    labels = rows[0][2:]
    require([field.split()[0] for field in labels] == fields, "metric order")
    values = []
    # xpu-smi 2.4 reports UTC time of day. Resolve the day relative to
    # launch and validate every point against the sampler lifetime.
    day = (start + delta) // (86400 * NS) * 86400 * NS
    previous = None
    for row in rows[1:]:
        require(len(row) == len(labels) + 2 and row[1] == "0", "device or columns")
        t = datetime.datetime.strptime(row[0], "%H:%M:%S.%f")
        stamp = day + ((t.hour * 60 + t.minute) * 60 + t.second) * NS + t.microsecond * 1000 - delta
        if stamp < start - NS:
            stamp += 86400 * NS
        require(start - NS <= stamp <= end + NS, "sample outside run")
        if previous is not None:
            require(.75 * NS <= stamp - previous <= 2 * NS, "sample interval")
        previous = stamp
        data = []
        for label, item in zip(labels, row[2:], strict=True):
            if label == REASON:
                require(item.strip() and len(item) <= 128, "empty or invalid clock reason")
                data.append(None if item == "N/A" else item)
                continue
            value = None if item == "N/A" else float(item)
            if value is not None:
                require(math.isfinite(value) and value >= 0, (label, item))
                if "(%)" in label:
                    require(value <= 100, (label, item))
                if label.startswith("temperature.") and value == 0:
                    value = None
            data.append(value)
        values.append((stamp, data))
    return labels, values


def summarize(labels, samples, begin, end):
    # Discard both edges and require the preceding sample inside the phase.
    interior = [y for (p, _), (t, y) in zip(samples, samples[1:])
                if begin + NS < p and t < end - NS]
    require(len(interior) >= 8 and samples[0][0] < begin + 5*NS and samples[-1][0] >= end - NS,
            "insufficient phase coverage")
    result = {}
    for label, col in zip(labels, zip(*interior, strict=True), strict=True):
        good = [x for x in col if x is not None]
        if label == REASON:
            result[label] = dict(Counter(good)) if good else None
            continue
        result[label] = ([len(good), min(good), statistics.median(good), max(good)] if good else None)
    return len(interior), result


def sample(log, done, fields):
    deadline = time.monotonic() + 1200
    while not done.wait(.25):
        require(time.monotonic() < deadline, "server startup deadline")
        if log.exists() and "VRAM free with everything loaded" in log.read_text(errors="replace"):
            break
    require(not done.is_set(), "no server marker")
    identity()
    before = offset()
    start = time.monotonic_ns()
    result = subprocess.run([SMI, "dump", "--device", "0", "--metrics", ",".join(fields),
                             "--interval", "1", "--number", str(COUNT)],
                            env={"PATH": "/usr/bin:/bin", "LANG": "C", "TZ": "UTC"},
                            text=True, capture_output=True, timeout=200, check=True)
    end = time.monotonic_ns()
    require(not result.stderr and len(result.stdout) < 256 * 1024,
            ("sampler warnings or excess output", result.stderr[:320]))
    require(abs(offset() - before) <= 50_000_000, "clock drift")
    identity()
    return parse(result.stdout, start, end, before, COUNT, fields)


def main():
    require(sys.argv[1:] in ([], ["lean"], ["extended"]) and digest(Path(sys.executable)) == PYTHON, "pinned interpreter")
    fields = {"lean": LEAN, "extended": EXTENDED}[sys.argv[1]] if sys.argv[1:] else FIELDS
    rev = git("rev-parse", "HEAD")
    require(rev == git("rev-parse", "@{u}") and not list(processes()), "busy or unpublished")
    admit(STATE)
    identity()
    started = int(time.time())
    info = json.loads(subprocess.check_output([SMI, "discovery", "-j"], timeout=20))
    device, = info["device_list"]
    require(device["pci_bdf_address"] == BDF and device["device_id"] == 0
            and "B570" in device["device_name"], "wrong GPU")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-xpu-"))
    print(root, flush=True)
    runs = []
    for label in ("before", "observed", "after"):
        done = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            probe = pool.submit(sample, root / label / "server.log", done, fields) if label == "observed" else None
            try:
                row, = process(root, rev, label, "Q", "code", 40960)
            finally:
                done.set()
            runs.append(row)
            print(label, {k: row[k] for k in ("request_sha256", "read_tokens", "generated_tokens",
                  "prompt_ms", "prompt_tps", "ttft_s", "decode_ms", "decode_tps", "drafts_accepted",
                  "drafts_offered", "reasoning_sha256", "output_sha256")}, flush=True)
            if probe:
                labels, samples = probe.result()
                span = row["client_interval"]
                for phase, a, b in (("pp", "request_begin", "first_output"),
                                    ("tg", "first_output", "request_end")):
                    print(phase, summarize(labels, samples, span[a + "_monotonic_ns"],
                                           span[b + "_monotonic_ns"]), flush=True)
        check_journal(started)
        admit(STATE)
    require(len({r["request_sha256"] for r in runs}) == 1, "request changed")
    same = len({tuple(r[k] for k in ("generated_tokens", "drafts_offered", "drafts_accepted",
                                     "reasoning_sha256", "output_sha256")) for r in runs}) == 1
    for key in ("prompt_ms", "decode_ms"):
        a, b, c = [r[key] for r in runs]
        print(key, "observer ratio", b / ((a+c)/2), "control spread", max(a,c)/min(a,c),
              "matched", same or key == "prompt_ms")


if __name__ == "__main__":
    main()
