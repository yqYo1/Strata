"""Check all QSA attention outputs on two serial PP prefixes."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import start_build as build
import dual_unit as unit
import pp_link
import pp_cold as cold
import live_mixed as live
from dual_unit import ROOT, LOCK, check
from row_pp.residency import ColdProfile

FILES = pp_link.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(unit.__file__), Path(cold.__file__))
)


REVISION = "bc68ccf78ad811c836bc8820bd27a210eee4eda0"
PRODUCTS = {
    "generate.cpp": [1031946, "2c8c13fc914da9b740be35b65e7a8d3217ce2871a770a00fe688f206f72cc37b"],
    "generate.o": [2413512, "f70fc38d5973cf4d53012351a8d91824f5ce2194ed801e33a459863fa97e828d"],
    "qsa_prompt_attn_esimd.dp.cpp": [
        51366,
        "d6a77018c3aa9f9d37b619f95760c72b84f2a86b07abb5d248c4abc73a75dbe6",
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        774960,
        "97afa20364035f63469eeb14cb0b71afaf796da920f4469ed56cdafe84c91e5a",
    ],
    "strata": [168244864, "5ed5406dcd792101b2f1f96b93ccefea8d769d05994f2e1316f50ba5ca628859"],
    "verify.cpp": [279732, "fb576c731ab2beb5d824c496a650092fe5c84aeafc6281a53ad94ce796498baa"],
    "verify.o": [951240, "774a89526777f37847d966113281c6821808650c0e697a2e90533850e656d0b8"],
}


def work():
    return Path(os.environ["STRATA_ROW_START"]).resolve(strict=True)


def coverage(data, mode, windows):
    tags = [(int(a), int(b)) for a, b in re.findall(rb"^ROWVALUE (\d+) (\d+)$", data, re.M)]
    want = []
    for rows in windows:
        want.extend([(mode, min(2048, rows - i)) for i in range(0, rows, 2048)] * 10)
    print("PV coverage", mode, len(tags), sum(n for a, n in tags), flush=True)
    check(tags == want and b"ROWVALUE_DIFF" not in data, ("PV coverage", tags[:16], tags[-16:]))


def guard():
    unit.validate(FILES)
    build.identity(work(), REVISION, PRODUCTS)
    check((pp_link.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA], "PP source")


def taps(data, first):
    rows = re.findall(
        rb"^strata serve: DFlash2: prompt context update, (\d+) rows at (\d+), ([0-9.]+) ms$", data, re.M
    )
    print("context update", rows, flush=True)
    check(
        len(rows) == 1 and tuple(map(int, rows[0][:2])) == (2042, first) and float(rows[0][2]) > 0,
        "batched prompt context",
    )
    check(
        not re.search(
            rb"UR_RESULT_ERROR|ZE_RESULT_ERROR|device lost|stall report|\[(ERROR|FATAL)\]|validation (failed|error)",
            data,
            re.I,
        ),
        "runtime evidence",
    )


def report(session):
    fd = session.log.fileno()
    size = os.fstat(fd).st_size
    tail = os.pread(fd, min(size, 2 << 20), max(0, size - (2 << 20)))
    for tag in (
        b"ROWVALUE",
        b"ROWREAD ",
        b"ROWUPLOAD ",
        b"ROWSWEEP ",
        b"Q4QSA ",
        b"DFlash2: prompt context update,",
        b"ROWCOPY ",
        b"stall report",
        b"Q4 residency checked",
        b"STATE_HASH",
        b"ROWPROCESS ",
    ):
        matched = [l[:200] for l in tail.splitlines() if tag in l]
        print(tag, len(matched), matched[-1:], flush=True)


def capture_report(data, early, first):
    (begin,) = re.finditer(rb"^ROWSTART ([01]) (\d+)$", data, re.M)
    entries = list(re.finditer(rb"^ROWCAPTURE (\d+) (\d+) (\d+)$", data, re.M))
    order = [int(m[1]) for m in entries]
    durations = {int(m[1]): int(m[2]) for m in entries}
    start = int(begin[2])
    actual = [int(m[1]) for m in entries if m.start() < begin.start()]
    widths = [int(x) for x in re.findall(rb"^strata verify: captured the (\d+)-token window ", data, re.M)]
    check(
        all(int(m[2]) > 0 and int(m[3]) >= 0 for m in entries)
        and len(durations) == len(entries) == data.count(b"ROWCAPTURE ")
        and set(order) <= set(range(9))
        and [t for t in order if t] == widths,
        "one observation per graph",
    )
    check(
        int(begin[1]) == early
        and start >= sum(durations[t] for t in actual)
        and actual == (list(range(1, 9)) if early else [])
        and (order[len(actual) :] == [0] if early else order[:2] == [first, 0]),
        ("capture phases", order, actual),
    )
    print("capture", early, start, [(int(m[1]), int(m[2]), int(m[3])) for m in entries], flush=True)
    return start, sum(v for t, v in durations.items() if t not in (0, first)) if not early else 0


def bounded(_work, ids, overlay, *, long, early, observed):
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "regular overlay")
    guard()
    cap = work()
    args, child = cold.arguments(cap, True)
    check(
        child["UR_ENABLE_LAYERS"] == "UR_LAYER_PARAMETER_VALIDATION"
        and child["STRATA_TRACE"] == "1"
        and child["STRATA_ROW_PP_BCS"] == "2"
        and child["STRATA_COPY_ENGINE"] == "0"
        and child["EnableDirectSubmission"] == "0"
        and child["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1"
        and not any(
            k.startswith(("STRATA_ROW_PP_SCORE", "STRATA_QWEN4_DF2_PREFILL", "STRATA_DF2_")) for k in child
        ),
        "check qualified controls",
    )
    child["STRATA_DF2_TIMING"] = "1"
    child["STRATA_ROW_CAPTURE_START"] = str(early)
    child["STRATA_DECODE_TIMING"] = "1"
    child["STRATA_ROW_PP_VALUE"] = "2"
    profile = ColdProfile(live.PROFILE)
    print("validated worker", cap, long, flush=True)
    with os.fdopen(os.memfd_create("validation-scores"), "w+b") as scores:
        if not long:
            child["STRATA_ROW_CHECK_SLOTS"] = "1"
            child["STRATA_ROW_CHECK_LOGITS_FD"] = str(scores.fileno())
        with live.worker(args, child, () if long else (scores.fileno(),)) as (session, boot):
            try:
                pp_link.public.boot(boot, profile)
                if long:
                    result, data, _ = cold.cold(session, cold.request(), profile, True, (16384, 16380))
                    check(
                        hashlib.sha256(result[1]).hexdigest()
                        == "7b331d2a4e203aa960adbe2a973361eb243bdf698b9eab10bcdaa034dd6d481e",
                        "GDN fingerprint",
                    )
                    check(result == observed.setdefault(long, result), "state or placement drift")
                    first = 30722
                else:
                    cmd = "GEN 8 temperature=0 pcie_frac=0.00000000 " + ",".join(map(str, ids))
                    lines, _ = session.read(b"ROWEND", cmd)
                    check(session.log.tell() < 32 << 20 and len(lines) < 1000, "worker output cap")
                    data = session.frame()
                    check(
                        re.findall(rb"^ROWREAD (.*)$", data, re.M)
                        == [b"0 4096 layer", b"4096 4100 verify"],
                        "read split",
                    )
                    live.cold_pp(profile, data, 4096, False, True)
                    live.clocks(data)
                    scores.seek(0)
                    logits = scores.read(48 * 248320 * 4 + 1)
                    live.decode(profile, data, lines, ids, 0, False, logits)
                    digest = hashlib.sha256(logits).hexdigest()
                    print("short logit digest", digest, flush=True)
                    check(digest == observed.setdefault(long, digest), "short logit drift")
                    check(
                        digest == "542df38aac2f47dd62fd384d938e415fe736757e2366203e5bb1823cb846c7ab",
                        "prior short logits",
                    )
                    first = 2054
                coverage(boot + data, 2, (16384, 16380) if long else (4096,))
                taps(boot + data, first)
                capture_report(boot + data, early, 4)
            except BaseException:
                report(session)
                raise
    guard()


def validate(run):
    observed = {}
    for long, early in ((False, 0), (False, 1), (True, 0), (True, 1)):
        t = int(time.time())
        try:
            run(live.packed.ORIGINAL, test=bounded, long=long, early=early, observed=observed)
        finally:
            log = subprocess.check_output(
                ["journalctl", "-k", "--since", f"@{t}", "--quiet", "--no-pager"], text=True, timeout=30
            )
            check(
                len(log) < 8 << 20
                and not re.search(
                    r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                    log,
                    re.I,
                ),
                log[-900:],
            )
        print("validated", long, early, flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("controlled PP check")

    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(5400)
        guard()
        if os.environ.get("STRATA_ROW_START_VERIFY") == "1":
            print("value identity", REVISION, PRODUCTS, flush=True)
        else:
            live.main(validate)
        signal.alarm(0)
