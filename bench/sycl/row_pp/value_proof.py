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
import value_build as build
import dual_unit as unit
import pp_link
import pp_cold as cold
import live_mixed as live
from dual_unit import ROOT, LOCK, check
from row_pp.residency import ColdProfile

FILES = pp_link.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(unit.__file__), Path(cold.__file__))
)


REVISION = "9aa443c4a67a310a811f13694fabbc2dff854513"
PRODUCTS = {
    "qsa_prompt_attn_esimd.dp.cpp": [51366, "d6a77018c3aa9f9d37b619f95760c72b84f2a86b07abb5d248c4abc73a75dbe6"],
    "qsa_prompt_attn_esimd.dp.o": [774984, "f573e8b1a749fa357e08f3d6deceed57fd69e473d4715e607eba20bd6493a77d"],
    "strata": [168244776, "03fa6c9a953f2a6b0538c6c766f95de4c84a26ba8f3464f12813c17820c70228"],
}


def work():
    return Path(os.environ["STRATA_ROW_VALUE"]).resolve(strict=True)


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


def bounded(_work, ids, overlay, *, long):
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
                    live.decode(profile, data, lines, ids, 0, False, scores.read(48 * 248320 * 4 + 1))
                    first = 2054
                coverage(boot + data, 2, (16384, 16380) if long else (4096,))
                taps(boot + data, first)
            except BaseException:
                report(session)
                raise
    guard()


def validate(run):
    for long in (False, True):
        t = int(time.time())
        try:
            run(live.packed.ORIGINAL, test=bounded, long=long)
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
        print("validated", long, flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("controlled PP check")

    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(2400)
        guard()
        if os.environ.get("STRATA_ROW_VALUE_VERIFY") == "1":
            print("value identity", REVISION, PRODUCTS, flush=True)
        else:
            live.main(validate)
        signal.alarm(0)
