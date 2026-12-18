"""Bounded, external B570 telemetry for the standard Unbound code request."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
import datetime
import json
import math
import re
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time

from compare import CODE, process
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


def timing_rows(text, row, *, sensitivity=False):
    # Earlier records belong to short calibration requests.
    lines = [line for line in text.splitlines() if "strata decode timing:" in line]
    require(lines and "strata decode GPU stages" not in text, "timing scope")
    print("window", lines[-1], flush=True)
    pattern = ("@ windows, avg T @, @ tokens/window, @ ms/window = verify @ "
               "(GPU-reach wait @ + per-layer host @ [plan @ actq @ jobs @ CPU @] + stage @) "
               "+ commit/emit @ + draft @; per layer-window: CPU experts @ (@ entries), VRAM hits @, PCIe @")
    match = re.fullmatch(re.escape(pattern).replace("@", r"(\d+(?:\.\d+)?)"),
                         lines[-1].split("strata decode timing: ")[1])
    require(match is not None, "timing format")
    fields = list(map(float, match.groups()))
    require(len(fields) == 18 and all(math.isfinite(x) for x in fields), "timing columns")
    (n, width, tokens, span, verify, wait, host, plan, quant, jobs, cpu, stage, commit, draft,
     misses, entries, hits, pcie) = fields
    require(n.is_integer() and n > 0 and (sensitivity or n == 271) and abs(width - (1 + row["drafts_offered"]/n)) <= .0051 and
            abs(tokens - row["generated_tokens"]/n) <= .0051 and
            abs(span - row["decode_ms"]/n) <= .006, "window accounting")
    gap = span - verify - commit - draft
    require((gap >= -.02 if sensitivity else abs(gap) < .05*span) and wait + host <= verify + .1 and stage <= verify + .1 and
            plan + quant + jobs + cpu <= host + .1, "timing nesting")
    if sensitivity:
        return gap, gap / span, n, misses, hits
    return verify, wait, host, cpu, commit, draft


def decode_intervals():
    require(digest(Path(sys.executable)) == PYTHON, "interpreter")
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev, "revision")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-window-"))
    print(root, flush=True)
    durations = []
    for i, active in enumerate((False, True, True, False)):
        label = str(i)
        row, = process(root, rev, label, "Q", "code", 40960, timing=active)
        require(row["read_tokens"] == 33184 and row["reasoning_sha256"] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff" and
                row["output_sha256"] == CODE and row["generated_tokens"] == 1949 and
                (row["drafts_accepted"], row["drafts_offered"]) == (1680, 1737), "decode work changed")
        log = (root / label / "server.log").read_text(errors="replace")
        require(("strata decode timing:" in log) == active, "unexpected instrumentation")
        print("interval", i, row["prompt_ms"], row["ttft_s"], row["decode_ms"], flush=True)
        durations.append(row["decode_ms"])
        if active:
            print("stages", timing_rows(log, row), flush=True)
    admit(STATE)
    print("timing ratio", sum(durations[1:3]) / (durations[0]+durations[3]), flush=True)


def exchange_check():
    require(digest(Path(sys.executable)) == PYTHON, "interpreter")
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev, "revision")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-exchange-"))
    print(root, flush=True)
    for label, fixed in zip(("0A", "1F", "2F", "3A"), (False, True, True, False)):
        row, = process(root, rev, label, "Q", "code", timing=True, static_code=fixed)
        log = (root / label / "server.log").read_text(errors="replace")
        print(label, *(row[k] for k in ("prompt_ms", "ttft_s", "decode_ms", "generated_tokens",
              "drafts_accepted", "drafts_offered", "reasoning_sha256", "output_sha256")), flush=True)
        print("uncovered ms, fraction, windows, CPU groups, hits",
              timing_rows(log, row, sensitivity=True), flush=True)
        if not fixed:
            require(row["output_sha256"] == CODE and row["generated_tokens"] == 1949 and
                    (row["drafts_accepted"], row["drafts_offered"]) == (1680, 1737) and
                    row["reasoning_sha256"] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff",
                    "adaptive control changed")
    admit(STATE)


def exchange_clocks(text, gap, span, *, measured=271, cap=96):
    lines = [x for x in text.splitlines() if "Q4 decode exchange" in x]
    timings = [x for x in text.splitlines() if "strata decode timing:" in x]
    require(lines and len(lines) == len(timings), "missing exchange records")
    print(lines[-1], flush=True)
    names = ("apply", "wait", "publish", "upload", "join", "worker")
    pattern = r"Q4 decode exchange slots=(\d+)" + "".join(
        " " + key + r"=(\d+),(\d+),(\d+),0" for key in names)
    match = re.fullmatch(pattern, lines[-1])
    require(match is not None, "invalid exchange clocks")
    slots, *fields = map(int, match.groups())
    apply, wait, publish, upload, join, worker = data = list(zip(*[iter(fields)] * 3))
    # generate.cpp counts rounds across requests. The last window can
    # start an exchange whose result is consumed only after this request.
    windows = [int(x) for x in re.findall(r"strata decode timing: (\d+) windows,", text)]
    require(windows == [4, 1, 1, 3, measured], "calibration windows")
    previous = sum(windows[:-1])
    jobs = sum(windows) // 4 - previous // 4
    completions = (sum(windows) - 1) // 4 - previous // 4
    require(apply[0] == windows[-1] and join[0] == worker[0] == jobs and
            wait[0] == publish[0] == upload[0] == completions and
            wait[0] <= slots <= cap * wait[0], "exchange counts")
    for count, wall, cpu in data:
        require(wall > 0 and cpu <= wall + count * 10000, "thread clock")
    require(sum(x[1] for x in (wait, publish, upload)) <= apply[1], "nested clocks")
    residual = gap - (apply[1] + join[1]) / (measured * 1e6)
    require(-.021 <= residual <= .05 * span, "unexplained interval")
    return slots, residual


def exchange_intervals():
    from screen import service
    require(digest(Path(sys.executable)) == PYTHON, "interpreter")
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev, "revision")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-clocks-"))
    print(root, flush=True)
    if sys.argv[1:] == ["admit"]:
        row, = service(root, rev, "layer", "q4")
        require(row["prompt_tokens"] == 4889, "short Q4 input")
        return
    pool = sys.argv[1:] in (["pool"], ["pool-clean"])
    expansion = sys.argv[1:] == ["expand"]
    factorial = expansion or sys.argv[1:] == ["mixed-qsa"]
    audit = sys.argv[1:] == ["table-check"]
    reverse = sys.argv[1:] == ["mixed-reverse"]
    mixed = factorial or audit or reverse or sys.argv[1:] in (["mixed-clocks"], ["mixed-clean"])
    narrow = sys.argv[1:] == ["narrow-clocks"] or mixed
    labels = ("0D", "1B", "2B", "3D") if pool else ("0A", "1T", "2T", "3A")
    reference = None
    if narrow:
        labels = ("0A", "1M", "2M", "3A") if mixed else ("0E", "1A", "2A", "3E")
        if audit:
            labels = ("0A", "1M")
        elif reverse:
            labels = ("0M", "1A", "2A", "3M")
        if factorial:
            labels = tuple(f"{i}{arm}" for i, arm in enumerate("AEBMMBEA"))
    if expansion:
        labels = tuple(f"{i}B" for i in range(10))
    for label in labels:
        expand = int("0124774210"[int(label[0])]) if expansion else None
        fused = label[-1] in ("M", "B") if mixed else None
        timed = narrow or label.endswith("T") or sys.argv[1:] == ["pool"]
        if mixed:
            timed = audit or sys.argv[1:] == ["mixed-clocks"]
        dep = int(label.endswith("D")) if pool else None
        row, = process(root, rev, label, "Q", "code", timing=timed, exchange=timed, pool_dep=dep,
                       service_mask=(4 if label[-1] in ("B", "E") else 0) if narrow else None,
                       combine=fused, res_check=audit, expand=expand)
        log = (root / label / "server.log").read_text(errors="replace")
        print(label, *(row[k] for k in ("prompt_ms", "ttft_s", "decode_ms", "decode_tps",
              "generated_tokens", "drafts_accepted", "drafts_offered", "reasoning_sha256",
              "output_sha256")), flush=True)
        if expansion:
            marks = sorted(int(x) for x in re.findall(r"^Q4 prefill expand down=(\d+)$", log, re.M))
            expected = sorted(size for bit, size in ((1, 1680), (2, 1152), (4, 2176)) if expand & bit)
            require(marks == expected, ("expansion markers", marks, expected))
            print("expansion", expand, marks, flush=True)
        require(row["output_sha256"] == CODE and row["generated_tokens"] == 1949 and
                (row["drafts_accepted"], row["drafts_offered"]) == (1680, 1737) and
                row["reasoning_sha256"] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff" and
                log.count("(493345 hits / 642560 lookups)") == 1, "changed code work")
        if mixed:
            check_publications(log, audit)
            records = [s for s in log.splitlines() if s.startswith("Q4 decode combine recorded")]
            print("recorded", label, records, flush=True)
            require(bool(records) == fused and all(
                re.fullmatch(r"Q4 decode combine recorded n=[2-8]", s) for s in records),
                "mixed decode recording")
        if narrow:
            from service import check_routes
            key = (row["request_sha256"], check_routes(log, [row], "code"))
            if factorial:
                require(key[0] == "89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32"
                        and key[1][-3:] == ("967", "2054356992", "967"), "factorial workload")
                require(not fused or sorted(int(s[-1]) for s in records) == list(range(2, 9)),
                        "incomplete mixed width coverage")
            if reference is None:
                reference = key
            require(key == reference and row["read_tokens"] == 33184 and not row["reused_tokens"]
                    and "Q4Stage " not in log and "Q4QSA " not in log, "narrow clock workload")
        if pool or narrow:
            placement = [s for s in log.splitlines() if "pool workers on logical processors" in s]
            print("pool", dep, placement, flush=True)
            require(row["read_tokens"] == 33184 and len(placement) == 1 and
                    "5 pool workers on logical processors 1,2,3,4,5, the host thread on 0 (draining too)"
                    in placement[0], "pool placement")
        require(("Q4 decode exchange" in log) == timed and ("strata decode timing:" in log) == timed,
                "unexpected clocks")
        if timed:
            gap, _, n, _, _ = timing_rows(log, row, sensitivity=True)
            require(n == 271, "window count")
            result = exchange_clocks(log, gap, row["decode_ms"] / n)
            print("slots and residual", result, flush=True)
            if narrow:
                require(result[0] == 5626, "changed adaptive placement")
    admit(STATE)


def check_publications(log, enabled):
    prefix = "Q4 residency checked"
    entries = [line for line in log.splitlines() if line.startswith(prefix)]
    if not enabled:
        require(not entries, "unexpected GPU table reads")
        return
    marker = "Q4 prefill calls=1 begin=0 count=1027 route=ordinary"
    require(log.count(marker) == 1, "calibration boundary")
    code = log.split(marker)[1].split("Q4 prefill calls=")[0].count(prefix)
    require(67 <= code <= 68 and len(entries) in (69, 70), ("publication coverage", code, len(entries)))
    require(all(line == prefix + " entries=10240 occupied=2244" for line in entries), "residency coverage")
    print("table checks", len(entries), "after calibration", code, flush=True)


def mixed_service(case, chunks=False):
    from service import check_routes, describe
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and digest(Path(sys.executable)) == PYTHON, "service inputs")
    require(case in ("agent", "prose"), "mixed service scope")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-mixed-" + case + "-"))
    print(root, flush=True)
    reference = None
    for i, arm in enumerate("HLLH" if chunks else "EBBE"):
        label = f"{i}{arm}"
        rows = process(root, rev, label, "Q", case, service_mask=4, combine=arm == "B",
                       agent_chunk=(4096 if arm == "H" else 2048) if chunks else None)
        log = (root / label / "server.log").read_text(errors="replace")
        check_routes(log, rows, case)
        check_publications(log, False)
        recorded = [s for s in log.splitlines() if s.startswith("Q4 decode combine recorded")]
        require(bool(recorded) == (arm == "B") and all(
            re.fullmatch(r"Q4 decode combine recorded n=[2-8]", s) for s in recorded), "mixed recording")
        require(all(x not in log for x in ("Q4 decode exchange", "strata decode timing:",
                                            "Q4Stage ", "Q4QSA ")), "unexpected observers")
        describe(rows)
        fields = ("request_sha256", "read_tokens", "reused_tokens", "generated_tokens",
                  "drafts_accepted", "drafts_offered", "reasoning_sha256", "output_sha256")
        work = [tuple(row[f] for f in fields) for row in rows]
        plans = [line for line in log.splitlines() if line.startswith("Q4 prefill calls=")]
        if reference is None:
            reference = work, plans
        for j, (actual, expected) in enumerate(zip(work, reference[0], strict=True)):
            require(actual == expected, ("first differing turn", j, actual, expected))
        if chunks:
            measured = plans[-7:-1]
            require(len(measured) == len(rows), "agent plan extent")
            for row, plan in zip(rows, measured, strict=True):
                parts = dict(v.split("=") for v in plan.split()[2:])
                n = row["read_tokens"] - 4
                layer = arm == "L" and n > 2048
                require(int(parts["begin"]) == row["reused_tokens"] and int(parts["count"]) == n
                        and parts["route"] == ("layer" if layer else "ordinary")
                        and int(parts["width"]) == (n if layer else 0)
                        and 0 < int(parts["slots"]) == int(parts["refilled"]) < 2244,
                        ("agent plan", row["read_tokens"], plan))
        else:
            require(plans == reference[1], "changed session placement")
    admit(STATE)


def prose_layers(conditional=False):
    from service import check_routes
    from natural import layer_inputs, routed_experts
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and digest(Path(sys.executable)) == PYTHON, "layer inputs")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-prose-layers-"))
    print(root, flush=True)
    refs = {}
    for label in (("0E", "1B") if conditional else ("0E", "1B", "2B", "3E")):
        folder = root / label
        path = folder / "session/layers"
        path.parent.mkdir(parents=True, mode=0o700)
        row, = process(folder, rev, label, "Q", "prose", service_mask=4, combine=label.endswith("B"), layers=path, conditional=conditional)
        log = (folder / label / "server.log").read_text(errors="replace")
        check_publications(log, False)
        plan = check_routes(log, [row], "prose")
        require(plan[-3:] == ("969", "2057895936", "969") and
                ("Q4 decode combine recorded" in log) == label.endswith("B"), "prose branch")
        require(path.is_file() and not path.is_symlink(), "missing layer trace")
        lines = path.read_text().splitlines()
        require(len(lines) % 40 == 0 and len(lines) > 15 * 40, "prose layers")
        widths = [int(x.split()[2]) for x in lines[15*40::40]]
        require(sum(w - 1 for w in widths) == row["drafts_offered"], "draft accounting")
        layers = layer_inputs(path, widths)
        routes, batches = routed_experts(log, path, 96, widths, prose=True)
        print(label, len(widths), row["generated_tokens"], row["drafts_accepted"], row["drafts_offered"],
              row["reasoning_sha256"], row["output_sha256"], digest(path), flush=True)
        if conditional:
            # Device-resident-only rows publish IDs but can leave x untouched.
            layers = [(w, x if any(v < 256 for v in group) else None, ids)
                      for (w, x, ids), group in zip(layers, routes[600:], strict=True)]
            print("conditional x", sum(x is not None for _, x, _ in layers), flush=True)
        # Hash only fields guaranteed published on all layers. Miss buffers
        # contain stale values at GPU-owned positions.
        sequences = dict(inputs=layers, placements=routes[600:], calibration=routes[:600], swaps=batches)
        for prior, ref in refs.items():
            for key, seq in sequences.items():
                old = ref[key]
                end = min(len(seq), len(old))
                pos = next((i for i in range(end) if old[i] != seq[i]), end)
                if pos == end and len(old) == len(seq):
                    print(prior, label, key, "equal", end, flush=True)
                else:
                    print(prior, label, key, "first", pos if key == "swaps" else divmod(pos, 40),
                          str(old[pos:pos+1])[:240], str(seq[pos:pos+1])[:240], flush=True)
        refs[label] = sequences
    admit(STATE)


def swap_trial():
    require(digest(Path(sys.executable)) == PYTHON, "interpreter")
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev, "revision")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-cap-"))
    print(root, flush=True)
    for i, cap in enumerate((96, 64, 64, 96)):
        label = f"{i}-{cap}"
        row, = process(root, rev, label, "Q", "code", timing=True, exchange=True, swaps=cap)
        log = (root / label / "server.log").read_text(errors="replace")
        print(label, *(row[k] for k in ("prompt_ms", "ttft_s", "decode_ms", "generated_tokens",
              "drafts_accepted", "drafts_offered", "reasoning_sha256", "output_sha256")), flush=True)
        gap, _, n, _, _ = timing_rows(log, row, sensitivity=True)
        print("slots and residual", exchange_clocks(log, gap, row["decode_ms"] / n,
                                                     measured=int(n), cap=cap), flush=True)
        if cap == 96:
            require(n == 271 and row["output_sha256"] == CODE and row["generated_tokens"] == 1949 and
                    (row["drafts_accepted"], row["drafts_offered"]) == (1680, 1737) and
                    row["reasoning_sha256"] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff" and
                    log.count("(493345 hits / 642560 lookups)") == 1, "changed control")
    admit(STATE)


def allocation_trial(order, timed):
    require(digest(Path(sys.executable)) == PYTHON, "interpreter")
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and not list(processes()), "busy or unpublished")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-allocation-"))
    print(root, flush=True)
    seen = {}
    for i, arm in enumerate(order):
        label = f"{i}{arm}"
        row, = process(root, rev, label, "Q", "code", timing=timed, exchange=timed, allocation=arm)
        log = (root / label / "server.log").read_text(errors="replace")
        hits = re.findall(r"decode expert cache hit rate: .*?[(](\d+) hits / (\d+) lookups[)]", log)
        require(hits and ("Q4 decode exchange" in log) == timed and
                ("strata decode timing:" in log) == timed, "cache diagnostic")
        work = tuple(row[k] for k in ("generated_tokens", "drafts_accepted", "drafts_offered",
                                       "reasoning_sha256", "output_sha256"))
        print("allocation", label, *(row[k] for k in ("prompt_ms", "prompt_tps", "ttft_s", "decode_ms")),
              *work, *hits[-1], flush=True)
        require(row["output_sha256"] == CODE and
                seen.setdefault(arm, (work, hits[-1])) == (work, hits[-1]), "work changed within arm or answer")
        if arm == "A":
            require(work[:3] == (1949, 1680, 1737) and hits[-1] == ("493345", "642560") and
                    work[3] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff", "control")
        if not timed and arm in ("B", "C", "D"):
            require(work[:3] == (2050, 1761, 1837 if arm == "C" else 1823) and
                    work[3] == "a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2" and
                    hits[-1] == (("534648", "676480") if arm != "C" else ("533007", "680960")),
                    "work changed since timed trial")
        if timed:
            gap, _, n, _, _ = timing_rows(log, row, sensitivity=True)
            print("slots and residual", exchange_clocks(log, gap, row["decode_ms"]/n,
                                                         measured=int(n)), flush=True)
    admit(STATE)


def eu_check():
    """Permission probe only. No model load or privileged execution."""
    import fcntl
    lock = STATE.parent / "post-reboot-tuning-20261007/owned-v0141-measurement.lock"
    simple = ["eu.active", "eu.stall", "eu.idle", "utilization.compute", "memory.bandwidth.utilization"]
    base = {"PATH": "/usr/bin:/bin", "LANG": "C", "TZ": "UTC"}
    guide = dict(base, HOME=str(Path.home()), LC_ALL="C")
    cases = [(simple, guide, "/"), (simple, base, "/"), (EXTENDED, base, "/"),
             (EXTENDED, base, None), (EXTENDED, guide, None), (simple, guide, "/")]
    rev = git("rev-parse", "HEAD")
    require(rev == git("rev-parse", "@{u}") and digest(Path(sys.executable)) == PYTHON, "unpublished or Python")
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        admit(STATE)
        identity()
        started = int(time.time())
        device, = json.loads(subprocess.check_output([SMI, "discovery", "-j"], timeout=20))["device_list"]
        require(device["pci_bdf_address"] == BDF and device["device_id"] == 0
                and "B570" in device["device_name"], "GPU")
        print(os.geteuid(), BDF, device["device_name"], flush=True)
        for fields, env, cwd in cases:
            require(not list(processes()) and git("rev-parse", "HEAD") == rev, "busy or changed")
            identity()
            result = subprocess.run([SMI, "dump", "--device", "0", "--metrics", ",".join(fields),
                                     "--interval", "1", "--number", "5"], capture_output=True, check=True,
                                    timeout=30, text=True, env=env, cwd=cwd)
            check_journal(started)
            require(len(result.stdout) < 32768 and not result.stderr, ("probe", result.stderr[:300]))
            header, *data = csv.reader(result.stdout.splitlines(), skipinitialspace=True)
            require([item.split()[0] for item in header[2:]] == fields and len(data) == 5, "fields")
            rows = []
            for row in data:
                require(len(row) == len(header) and row[1] == "0", "device")
                rows.append([row[fields.index(name)+2].strip() for name in simple])
            print("probe", len(fields), "guide" if env == guide else "base", cwd or "repo", rows, flush=True)
        identity()
        admit(STATE)


def serial_guard(audit):
    from service import check_routes, describe
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and not git("status", "--porcelain")
            and digest(Path(sys.executable)) == PYTHON, "guard inputs")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-guard-"))
    print(root, flush=True)
    for label in ("0A", "1L", "2N", "3A"):
        row, = process(root, rev, label, "Q", "code", service_mask=4, combine=True, guard=(label[-1], audit))
        log = (root / label / "server.log").read_text(errors="replace")
        describe([row])
        check_routes(log, [row], "code")
        check_publications(log, audit)
        require(row["request_sha256"] == "89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32"
                and row["output_sha256"] == CODE and row["generated_tokens"] == 1949 and
                (row["drafts_accepted"], row["drafts_offered"]) == (1680, 1737) and
                row["reasoning_sha256"] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff"
                and log.count("(493345 hits / 642560 lookups)") == 1, "changed work")
        require(sorted(re.findall(r"^Q4 decode combine recorded n=([2-8])$",log,re.M)) == list("2345678"),
                "combine widths")
        print("verified", label, flush=True)
    admit(STATE)


def split_screen():
    from screen import REPO
    from service import check_routes, describe
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and not git("status", "--porcelain")
            and digest(Path(sys.executable)) == PYTHON, "split inputs")
    admit(STATE)
    for name in ("tools/gguf_reader.py", "bench/sycl/q4_mixed_loader.py",
                 "bench/sycl/q4_mixed_layout.py", "bench/sycl/q4_residency_failure.py"):
        require(git("hash-object", name) == git("rev-parse", rev + ":" + name), name)
    sys.path.insert(0, str(REPO / "bench/sycl"))
    from q4_mixed_loader import descriptor, projections, SOURCE, TRUNK, INDEX, mixed_layout
    from q4_mixed_layout import DIGESTS
    require(digest(INDEX) == DIGESTS[INDEX], "native table")
    data = descriptor(mixed_layout(projections(SOURCE), projections(TRUNK),
                                  INDEX.read_text().splitlines()[1:]))
    root = Path(tempfile.mkdtemp(prefix="strata-q4-split-"))
    print(root, flush=True)
    with tempfile.TemporaryDirectory(prefix="strata-q4-overlay-") as folder:
        overlay = Path(folder)
        for f in INDEX.parent.iterdir():
            if f == INDEX:
                (overlay / f.name).write_text(data)
            else:
                (overlay / f.name).symlink_to(f)
        result = {}
        for label in ("0A", "1B", "2B", "3A"):
            arm = label[-1]
            split = arm == "B"
            require(digest(overlay / INDEX.name) ==
                    "1ebd4cc89eb906683c910c02c93dcbb99bd647b2abed7a6d0dbf8cc38f559c29", "split digest")
            row, = process(root, rev, label, "Q", "code", service_mask=4, combine=True,
                           cold_code=True, split_pack=overlay if split else None)
            log = (root / label / "server.log").read_text(errors="replace")
            describe([row])
            check_routes(log, [row], "code")
            slots = 2394 if split else 2244
            audits = [x for x in log.splitlines() if x.startswith("Q4 residency checked")]
            require(log.count("Q4 prefill calls=") == 1 and len(audits) >= 30
                    and all(x == f"Q4 residency checked entries=10240 occupied={slots}" for x in audits),
                    ("cold coverage", len(audits)))
            print("publications", len(audits), slots, flush=True)
            require(row["request_sha256"] == "89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32"
                    and row["output_sha256"] == CODE and row["drafts_accepted"] >= .60*row["drafts_offered"],
                    "code task or acceptance")
            marks = sorted(re.findall(r"^Q4 mixed expert layer=(\d+) gate=12 up=8 down=(\d+) bytes=(\d+)$",log,re.M))
            want = [(str(i),"14","2564096") if i in (0,1,2,3,7) else (str(i),"12","2293760") for i in range(10)]
            require(marks == (want if split else []), ("mixed roles",marks))
            downs = sorted(re.findall(r"^Q4 mixed prefill expand down=(\d+)$",log,re.M))
            require(downs == (["1152","1680"] if split else []), ("mixed expansion",downs))
            require(sorted(re.findall(r"^Q4 decode combine recorded n=([2-8])$",log,re.M)) == list("2345678"),
                    "combine widths")
            key = tuple(row[k] for k in ("generated_tokens","drafts_accepted","drafts_offered","reasoning_sha256"))
            if not split:
                print("matches warmed legacy", key == (
                    1949,1680,1737,"7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff"),
                    flush=True)
            require(result.setdefault(arm,key) == key, ("repeat work",key))
            print("verified",label,marks,downs,flush=True)
    admit(STATE)


def history_screen(isolate=False):
    import hashlib
    from service import check_routes, describe
    from natural import layer_inputs, routed_experts, first_layer
    rev = git("rev-parse", "HEAD")
    require(git("rev-parse", "@{u}") == rev and not git("status", "--porcelain")
            and digest(Path(sys.executable)) == PYTHON, "history inputs")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-history-"))
    print(root, flush=True)
    refs = {}
    order = ("fixed-cold", "fixed-97-cold") if isolate else ("cold", "warm", "fixed-warm", "fixed-cold")
    for label in order:
        cold, fixed = label.endswith("cold"), label.startswith("fixed")
        folder = root / label
        path = folder / "session/layers"
        path.parent.mkdir(parents=True, mode=0o700)
        row, = process(folder, rev, label, "Q", "code", service_mask=4, combine=True,
                       layers=path, cold_code=cold, history_fixed=fixed, isolate97=label == "fixed-97-cold")
        log = (folder / label / "server.log").read_text(errors="replace")
        check_publications(log, False)
        plan = check_routes(log, [row], "code")
        describe([row])
        require(log.count("Q4 prefill calls=") == (1 if cold else 5)
                and plan[-3:] == ("967", "2054356992", "967") and row["output_sha256"] == CODE
                and "Q4 decode combine recorded" in log, "history route")
        hits, lookups = map(int,re.findall(r"\((\d+) hits / (\d+) lookups\)",log)[-1])
        windows = lookups // 320 - row["drafts_offered"]
        lines = path.read_text().splitlines()
        require(lookups % 320 == 0 and windows > 0 and len(lines) % 40 == 0, "window extent")
        prefix = len(lines) // 40 - windows
        require(prefix == 15 if not cold else prefix in (0,6), ("prefix",prefix))
        widths = [int(x.split()[2]) for x in lines[prefix*40::40]]
        require(sum(w - 1 for w in widths) == row["drafts_offered"], "draft extent")
        layers = layer_inputs(path, widths)
        routes, batches = routed_experts(log, path, 96, widths, history=(cold,fixed,prefix))
        print(label, "prefix",prefix,"windows",windows,"hits",hits,lookups,"swaps",
              len(batches),sum(map(len,batches)),digest(path),
              hashlib.sha256(repr(routes).encode()).hexdigest(),flush=True)
        key = (row["reasoning_sha256"], row["generated_tokens"], row["drafts_accepted"], row["drafts_offered"])
        if fixed in refs:
            old, old_routes, old_key = refs[fixed]
            delta = first_layer(old,layers)
            branch = next(((divmod(i,40),a,b) for i,(a,b) in enumerate(zip(old_routes,routes)) if a != b),None)
            print("first",fixed,delta,branch,"same result",old_key == key,flush=True)
            if isolate:
                require(branch is not None and branch[0] == (0,2) and old[:3] == layers[:3]
                        and old_routes[2][3] == 97 and routes[2][3] == 353
                        and old_routes[2][:3]+old_routes[2][4:] == routes[2][:3]+routes[2][4:]
                        and old_routes[3] == routes[3] and old[2][1] == 0x0751fb86f00af86a
                        and old[3][1] == 0x9aad7b3b06c6d875 and layers[3][1] == 0xccedcf2c718996c7
                        and old[4][2] == 0xd6c8410bbbc2a2a7 and layers[4][2] == 0x67e167cce048b347
                        and old_routes[4][:5] == routes[4][:5] and old_routes[4][7] == routes[4][7]
                        and old_routes[4][5:7] == routes[4][5:7][::-1] == (360,506),
                        "single-slot reproduction")
                print("reproduced first placement, activation and rank swap", flush=True)
            elif fixed:
                require(not delta and old == layers and old_routes == routes and old_key == key,
                        "fixed history drift")
        refs[fixed] = layers,routes,key
    admit(STATE)


def main():
    if sys.argv[1:] == ["isolate97"]:
        return history_screen(True)
    if sys.argv[1:] == ["history"]:
        return history_screen()
    if sys.argv[1:] == ["split"]:
        return split_screen()
    if sys.argv[1:] in (["guard"], ["guard-clean"]):
        return serial_guard(sys.argv[1] == "guard")
    if sys.argv[1:] == ["agent-chunk"]:
        return mixed_service("agent", chunks=True)
    if sys.argv[1:] == ["prose-conditional"]:
        return prose_layers(True)
    if sys.argv[1:] == ["prose-layers"]:
        return prose_layers()
    if sys.argv[1:] in (["mixed-agent"], ["mixed-prose"]):
        return mixed_service(sys.argv[1][6:])
    if sys.argv[1:] == ["eu-check"]:
        return eu_check()
    if sys.argv[1:] == ["loan-clean"]:
        return allocation_trial("ABDDBA", False)
    if sys.argv[1:] == ["allocation-clean"]:
        return allocation_trial("CBAABC", False)
    if sys.argv[1:] == ["allocation"]:
        return allocation_trial("ABCCBA", True)
    if sys.argv[1:] == ["cap"]:
        return swap_trial()
    if sys.argv[1:] in (["admit"], ["expand"], ["mixed-qsa"], ["mixed-reverse"], ["table-check"], ["mixed-clocks"], ["mixed-clean"], ["clocks"], ["narrow-clocks"], ["pool"], ["pool-clean"]):
        return exchange_intervals()
    if sys.argv[1:] == ["exchange"]:
        return exchange_check()
    if sys.argv[1:] == ["windows"]:
        return decode_intervals()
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
