"""Exercise the serial Unbound API on both validated physical expert layouts."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capacity_build as build
import extent
import live_mixed as live
import room_test
import row_http as http
from row_pp.residency import ColdProfile
from run import ROOT, LOCK, check, digest, git

REVISION = "43131dc02b8df3c52ee4423d2af48984f098ec98"
PRODUCTS = {
    "generate.cpp": [1031139,"ea6daa83d5ace1a08407fe1158cf777ca94d1aeae24277d951d31303bfddd11e"],
    "generate.o": [2412064,"0d34263a5b4d8ad70dfd3b5ecfa2b31213f8b9fee7664ca4a2ab00b22885e39a"],
    "strata": [167962520,"1b9bb2cd251d41731369be09141e23f9b8622101439170d15916f29030a998bb"],
}
SERVER = [
    "cff0b7fa9e0fd315dd97b7278d662d2c29bf92c9b381d3d1ea03cf5186078da9",
    "bedaf8f45825f531cfb355e930bc4df7a55ff0ac4510f6f8d013e351f147e5a2",
    "8c8ea10dd9f48652734d22293edc8b8e71c5328b825ec7e68758912a9d86e811",
]
CONFIG = "d1072d5d8ce7fe4cdf54acd9a44103e1ddcf2a2ab18ed7dbb5b317ca8f71a8da"
CAP = 64 << 20
api = http.api


def verify(work):
    build.identity(work, REVISION, PRODUCTS)
    room_test.validate()
    for path in (Path(__file__).resolve(), HERE/"extent.py", HERE/"extent_build.py", *(HERE.parent / name for name in
                 ("row_service.py", "row_context.py", "row_http.py", "panel_api.py"))):
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1]+":"+str(path.relative_to(ROOT))), path)
    check(digest(http.STATE/"serve.json") == CONFIG and http.PYTHON == room_test.PYTHON,
          "service configuration")
    check(not http.service.ARENA and http.route.CONTEXT == live.CONTEXT, "legacy HTTP override")


def serve_options(work, overlay, tmp, key, width, *, coding=False, instrument=None):
    terminal = room_test.stage(tmp)
    intel = tmp/"engine/sycl/serve/server_intel.py"
    entry = terminal/"serve/server.py"
    check([digest(path) for path in (entry, entry.parent/"server_parts/base.py",
                                     entry.parent/"test_server.py")] == SERVER, "tested service")
    http.observe_requests(entry, coding=coding)
    args, child = live.options(build.BASE, overlay, False, True)
    check(args[1] == "--serve" and args[args.index("--suffix-draft")+1] == "0",
          "serial DF2")
    args[0] = work/"strata"
    for name in ("STRATA_ROW_MIXED_AUDIT", "STRATA_ROW_CHECK_COPY", "STRATA_ROW_CHECK_SLOTS",
                 "STRATA_QWEN4_RES_CHECK", "STRATA_ROW_CHECK_POLICY", "STRATA_QWEN4_DECODE_ROUTES",
                 "STRATA_STATE_HASH", "STRATA_STATE_HASH_GDN", "STRATA_TRACE",
                 "STRATA_QWEN4_DECODE_WINDOWS", "UR_ENABLE_LAYERS", "STRATA_DOORBELL_CHECK"):
        del child[name]
    check(child["STRATA_QWEN4_DECODE_BUDGET"] == "3" and child["STRATA_ROW_PROCESS_CPU"] == "1"
          and child["STRATA_QWEN4_PREFILL_REPORT"] == "1", "model policy")
    child.update(STRATA_QWEN4_LM_MAX_W=str(width), STRATA_WATCHDOG_S="150",
                 STRATA_API_KEY=key, STRATA_KEEP_LEFTOVERS="1", HOME=str(tmp))
    if instrument is not None:
        if coding:
            # Permit a verified worker and the two fixed phase policies only.
            # No timing, trace, output budget or per-task changes on Harbor.
            original, before = tuple(args[1:]), child.copy()
            instrument.configure_coding(args, child)
            policies = ("STRATA_ROW_PP_VALUE", "STRATA_ROW_CAPTURE_START")
            check(tuple(args[1:]) == original and all(
                k not in before and child.get(k) in ("0", "1") for k in policies
            ) and {k:v for k,v in child.items() if k not in policies} == before,
                  "coding worker controls")
        else:
            instrument.configure(args, child)
    cfg = api.cached_config(http.STATE/"serve.json")
    cfg.update(exe=str(args[0]), args=list(map(str, args[2:])), cwd=str(terminal),
               log=str(tmp/"worker.log"), reasoning_budget_tokens=262144,
               answer_budget_tokens=131072, max_tokens=0)
    path = tmp/"serve.json"
    path.write_text(json.dumps(cfg))
    cmd = [http.PYTHON, "-Bs", intel, "--engine", "strata", "--config", path, "--host",
           "127.0.0.1", "--port", str(api.PORT), "--offline"]
    print("service", digest(entry), digest(intel), overlay.name, width, flush=True)
    return cmd, child, cfg


def boot(log, profile):
    slots = profile.slots(live.BUDGET)
    free, = re.findall(rb"(\d+) MiB of VRAM free with everything loaded", log)
    print("admission", slots, profile.total, int(free), flush=True)
    check(int(free) >= 512 and
          live.numbers(log, rb"pre-filled (\d+) of (\d+) slots from the profile") == [(slots, slots)],
          "physical admission")
    for marker in (b"DFlash2 drafter on", b"selector codebooks: Q4_0 rows",
                   b"PLE table locked in RAM", b"KV streaming: 20480 of 1048576 cells",
                   b"Qwen4 serial decode budget 3"):
        check(log.count(marker) == 1, marker)


def prefill(data, profile, width):
    # The worker publishes a physical loan on relayout and one sweep per macro window.
    # Repeated conversation turns can have different owners, even on the same loan.
    records = lambda pattern: live.numbers(data, pattern)
    limits = records(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    plans = records(rb"^Q4 prefill calls=(\d+) begin=-?\d+ count=(\d+) route=\w+ "
                    rb"width=(\d+) chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)$")
    bridge = records(rb"^ROWBRIDGE (\d+) (\d+)$")
    spans = records(rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    traffic = records(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    qsa = records(rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
    print("PP routes", len(plans), len(limits), len(traffic), sum(t[0] for t in traffic),
          "attention rows", sum(q[1] for q in qsa), flush=True)
    check(len(plans) == len(re.findall(rb"^strata serve: prompt [0-9]+ tokens ", data, re.M)) > 0, "plan count")
    check(len(traffic) == len(bridge) == len(spans) == len(qsa) and
          bool(traffic) == bool(limits) == any(p[0] for p in plans), "PP coverage")
    check(records(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$") == [(2, 40, s) for s, _ in traffic] and
          records(rb"^ROWPLANES (\d+) (\d+)$") == [(7, n*320) for _, n, _, _ in qsa], "BCS and MoE")
    check(sum(n for _, n, _, _ in qsa) == sum(p[1] for p in plans), "QSA read count")
    for calls, count, w, chunk, lent, capacity, returned in plans:
        if not calls:
            check(count == lent == capacity == returned == 0, "unexpected workspace")
        else:
            check(count > 0 and 0 < w <= width and chunk == 2048 and 0 < returned <= lent and
                  (calls > 1 or returned == lent) and capacity > 0, "PP workspace")
    for (on, runs, peak), (eligible, extra), (sent, kept), (mask, n, sel, attn) in zip(
            spans, bridge, traffic, qsa):
        check(eligible == on == 1 and 0 < peak <= 19 and peak <= runs <= 40*peak and
              extra <= sent and sent+kept == profile.total, "PP transfer balance")
        check(mask == 5 and 0 < n <= width and sel == attn == n*10, "paired QSA dispatch")
    slots = profile.slots(live.BUDGET)
    for first, end, actual, size, need in limits:
        check(end == actual == slots and 0 < first < end and
              profile.offset[end]-profile.offset[first] == size >= need >
              profile.offset[end]-profile.offset[first+1], "physical loan extent")
    if limits and plans[0][0] == 1:
        n = plans[0][1]
        w = plans[0][2]
        windows = (n+w-1)//w
        prediction = profile.audit(live.BUDGET, limits[0], bridge[:windows],
                                   spans[:windows], traffic[:windows])
        check([q[1] for q in qsa[:windows]] == [min(w, n-i) for i in range(0, n, w)] and
              plans[0][4:] == (prediction["loan"], prediction["capacity"], prediction["loan"]),
              "cold PP plan")
        print("cold PP", plans[0], prediction, flush=True)
    return plans, qsa


def audit(data, profile, width, case):
    check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                        rb"stall report|watchdog abort|^FATAL |^ERR ", data, re.I|re.M), "engine fault")
    plans, qsa = prefill(data, profile, width)
    limits = re.findall(rb"^ROWLIMIT (.+)$", data, re.M)
    passes = re.findall(rb"^ROWGEN (.+)$", data, re.M)
    print("request limits", limits, "native commands", passes, flush=True)
    check(len(passes) == len(plans) and qsa, "native accounting")
    if case == "chat":
        check(len(limits) == 4 and data.count(b"thinking budget reached") >= 2, "forced continuations")
        for i, line in enumerate(limits):
            n, think, limit, reasoning, answer = line.split()
            check(think == b"1" and int(limit) == (live.CONTEXT-int(n) if i < 2 else 24)
                  and (reasoning, answer) == ((b"8", b"8"), (b"12", b"8"), (b"None", b"0"),
                                               (b"262144", b"131072"))[i], "chat limits")
    else:
        check(limits == [b"1048575 1 1 None 0"]*2 and passes == [b"GEN 1 1048575"]*2,
              "last public output")
        check(plans[0][0] == 1 and plans[0][1] > 1048500 and plans[0][2] == 8192
              and plans[1][0] == 0 and len(qsa) == 128, "deep path and warm reuse")
    phases = re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) (\d+) (\d+)$", data, re.M)
    check([p[0] for p in phases] == [b"pp", b"refill", b"gap", b"tg"]*len(passes),
          "process CPU coverage")
    print("phase us", [(p.decode(), int(w), int(u), int(s), int(v), int(r))
                       for p, w, u, s, v, r in phases], flush=True)


def collect(proc, log, worker, *, kv_summary=False):
    # DONE can reach the client before the worker logs the prompt and
    # decode summary. Wait outside the timed requests, including pass two.
    server = os.pread(log.fileno(), log.tell(), 0)
    expected = len(re.findall(rb"^ROWGEN ", server, re.M))
    check(expected > 0, "missing native request")
    check(not kv_summary or expected == 1, "KV counters need one fresh pass")
    end = time.monotonic() + 10
    with worker.open("rb") as stream:
        tail = bytearray()
        while True:
            check(proc.poll() is None and len(server)+worker.stat().st_size < CAP, "worker health")
            tail.extend(stream.read(CAP-len(server)-len(tail)))
            if len(re.findall(rb"^strata serve: prompt [0-9]+ tokens [^\n]+\n", tail, re.M)) >= expected:
                # Streaming counter readback can still be running after DONE and
                # the prompt summary. Require a complete line on the timed probe.
                if not kv_summary or re.search(rb"^strata serve: KV streaming: [^\n]+\n", tail, re.M):
                    break
            check(time.monotonic() < end, "late native summary or KV counters")
            time.sleep(0.02)
    return server+b"\n"+tail


def drive(work, overlay, width, request, review, *, coding=False, instrument=None, kv_summary=False):
    """Start a fresh worker and check the native passes after the client finishes."""
    verify(work)
    profile = ColdProfile(live.PROFILE, mixed=overlay == live.packed.MIXED)
    check(int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) >= 62*1024**2, "RAM")
    key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="strata-row-http-") as d, tempfile.TemporaryFile() as log:
        tmp = Path(d)
        cmd, child, cfg = serve_options(work, overlay, tmp, key, width, coding=coding, instrument=instrument)
        worker = Path(cfg["log"])
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", api.PORT))
        limit = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (CAP, limit[1]))
        try:
            proc = subprocess.Popen(cmd, cwd=tmp/"terminal", env=child, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limit)
        try:
            pid = http.admission(proc, key, child, cfg)
            check(worker.stat().st_size < CAP, "boot log limit")
            boot(worker.read_bytes(), profile)
            response = request(proc, key, pid, cfg["model_name"])
            check(proc.poll() is None and log.tell()+worker.stat().st_size < CAP, "log limit")
            result = review(collect(proc, log, worker, kv_summary=kv_summary), profile, response)
        except BaseException:
            for stream in (log, worker if worker.exists() else None):
                if stream is None:
                    continue
                def tail(s):
                    return os.pread(s.fileno(), 32768, max(0, os.fstat(s.fileno()).st_size-32768))
                if stream is log:
                    data = tail(stream)
                else:
                    with stream.open("rb") as f:
                        data = tail(f)
                for line in data.splitlines()[-95:]:
                    if re.match(rb"^(ROW(?:PPARENA|SWEEP|BRIDGE|PROCESS|LIMIT|GEN) |Q4 (loan|prefill) |"
                                rb"strata (?:serve: (?:prompt |watchdog)|generate: pre-filled )|"
                                rb"(?:RuntimeError|ImportError|ModuleNotFoundError|ValueError): )", line):
                        print(line[:260].replace(key.encode(), b"<key>"), flush=True)
            raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(30)
    verify(work)
    if instrument is not None:
        instrument.verify()
    return result


def session(_, ids, overlay, *, work, case, width):
    def request(*inputs):
        if case == "chat":
            return http.chat(*inputs)
        check(case == "edge", "public context case")
        return http.edge(*inputs, reserve=0)

    def review(data, profile, response):
        audit(data, profile, width, case)

    return drive(work, overlay, width, request, review)


def native(_, prompt, overlay, *, work, snapshot, restored=None):
    """Exercise the clipped public GEN window after rejection of one excess ID."""
    size = 32768
    cut = size-17
    verify(work)
    args, child = extent.options(work, overlay, size)
    args[0] = work/"strata"
    child["STRATA_DF2_RING_STATS"] = "1"
    ids = extent.fixture(size)
    profile = ColdProfile(live.PROFILE, mixed=True)
    with live.worker(args, child, size=size) as (session, boot_log):
        check(live.numbers(boot_log, rb"pre-filled (\d+) of (\d+) slots from the profile") ==
              [(2048, 2048)], "public admission")
        if restored is None:
            first, (state, layers) = extent.step(session, profile, ids[:cut], 0, 1)
            check(first == [271] and b" ".join(state) ==
                  b"0188e465d128bca7 20d041a6d1590877 cda2fe2ab5dd86c4 f2fd89f5d99c16c5 "
                  b"318cfe20422f9bea 434,4325 648062d63539eb59" and
                  hashlib.sha256(layers).hexdigest() ==
                  "3bab1b75bba8f275785bf0b1bee22daba97cd0ba25c7f9b4f12a53a3070893ed",
                  "32K state before tail")
            ack = extent.snapshot_reply(session, b"SAVED", f"SAVE {snapshot}")
            saved = (snapshot.stat().st_size, digest(snapshot))
            check(0 < saved[0] < 1 << 30, "32K snapshot budget")
        else:
            saved = restored
            check((snapshot.stat().st_size, digest(snapshot)) == saved, "snapshot identity")
            ack = extent.snapshot_reply(session, b"RESTORED", f"RESTORE {snapshot}")
        check(list(map(int, ack[1:3])) == [cut, saved[0]], "public checkpoint")
        session.frame()
        ids[cut] = 271
        tail = ids[:size-8]
        lines, err = session.read(b"ERR", "GEN 9 "+",".join(map(str, tail)))
        check(not lines and b" ".join(err) ==
              b"ERR prompt (32760 tokens) + max_new (9) exceeds the context (32768)",
              "context limit")
        session.frame()
        offset = session.log.tell()
        result = extent.step(session, profile, tail, cut, 8)
        frame = os.pread(session.log.fileno(), session.log.tell()-offset, offset)
        stats = live.numbers(frame, rb"^strata dflash2 ring: request (\d+) resume (\d+) of (\d+): "
                             rb".* rebuilt (\d+) rows \(missing (\d+)\) in ")
        print("public ring", saved, "after restore", restored is not None, stats, flush=True)
        check(len(result[0]) == 8 and len(stats) == 1, "tail coverage")
        (_, resume, n, rebuilt, missing), = stats
        check(resume == cut and n == len(tail) and rebuilt + missing <= resume-(n-2047),
              "ring coverage")
        if restored is not None:
            check(missing == resume-(n-2047), "fresh ring")
        else:
            check(missing == 0, "live ring")
    verify(work)
    return saved, result


def main():
    # Validate both complete overlays once, then check the file identities
    # on both sides of each worker. Each worker still gets its own cache.
    cases = {
        "smoke": (("native", "mixed"), ("chat", "mixed"), ("chat", "original")),
        "deep": (("edge", "mixed"), ("edge", "original")),
    }[os.environ["STRATA_ROW_PUBLIC_CASE"]]
    work = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)
    verify(work)
    def exercise(run):
        for case, variant in cases:
            overlay = live.packed.MIXED if variant == "mixed" else live.packed.ORIGINAL
            print("begin", case, variant, sys.argv[1], work, flush=True)
            if case == "native":
                state = live.context.STATE
                check(shutil.disk_usage(state).free >= 2 << 30, "snapshot space")
                with tempfile.TemporaryDirectory(prefix="public-context-", dir=state) as target:
                    path = Path(target)/"tail.bin"
                    baseline = run(overlay, test=native, work=work, snapshot=path)
                    check(baseline == run(overlay, test=native, work=work, snapshot=path,
                                          restored=baseline[0]), "public target after RESTORE")
            else:
                run(overlay, test=session, work=work, case=case, width=16384)
            print("public trial complete", case, variant, flush=True)
    live.main(exercise)


if __name__ == "__main__":
    def expired(*_):
        raise TimeoutError("public context trial")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(42000 if os.environ["STRATA_ROW_PUBLIC_CASE"] == "deep" else 3600)
        main()
        signal.alarm(0)
