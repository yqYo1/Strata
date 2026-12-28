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


REVISION = "2069eebed17afb8e962e3c15effad426b5c9bdfe"
PRODUCTS = {
    "generate.cpp": [1031946, "2c8c13fc914da9b740be35b65e7a8d3217ce2871a770a00fe688f206f72cc37b"],
    "generate.o": [2413512, "3788dbea823da8a1707005e4df471c923f49e6eb57179696d73e03f901ad8b18"],
    "qsa_prompt_attn_esimd.dp.cpp": [
        56666,
        "ed38b057e9aa31580d93c9d81cae23aab04863b4c7691cef9c5f40e917b7f5d0",
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        806752,
        "0036dc431e7dcdf05dd3e0c80fb6dbb8878c02847f563eeedaa48c490967da83",
    ],
    "strata": [168281904, "fd83d23781e241a131f488fa522d967abdb3de33af916b8feafb34966dcee72f"],
    "verify.cpp": [279732, "fb576c731ab2beb5d824c496a650092fe5c84aeafc6281a53ad94ce796498baa"],
    "verify.o": [951240, "a2f5466c485cfe19219538f093dcf1828de40db7cc3f0200b91141116a198072"],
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


class Evidence:
    """Read exactly one native response. Report locations before the original guards."""

    def __init__(self, session, observed):
        self.session = session
        self.observed = observed
        self.digests = {}

    def read(self, *args):
        lines, reply = self.session.read(*args)
        self.lines = lines
        return lines, reply

    def compare(self, name, values):
        self.digests[name] = hashlib.sha256(b"\n".join(values)).hexdigest()
        base = self.observed.setdefault(("trace", name), values)
        diff = next(
            (i for i, (x, y) in enumerate(zip(base, values)) if x != y), min(len(base), len(values))
        )
        tag = "same" if diff == len(base) == len(values) else str(diff)
        print("first", name, len(values), hashlib.sha256(b"\n".join(values)).hexdigest(), tag, flush=True)
        if tag != "same":
            print("boundary", name, base[diff : diff + 1], values[diff : diff + 1], flush=True)

    def frame(self):
        data = self.session.frame()
        self.compare("edges", [line for line in re.findall(rb"^ROWVEDGE \d+ [01] (.*)$", data, re.M)])
        # Stable across the weak and strong comparison modes.
        self.compare("routes", re.findall(rb"^Q4 routes (.*)$", data, re.M))
        self.compare("windows", re.findall(rb"^strata qwen4 decode window: (.*)$", data, re.M))
        ids = [line.split()[1] for line in self.lines if line.startswith(b"T ")]
        self.compare("tokens", ids)
        gdn = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", data, re.M)
        if gdn:
            self.compare("gdn", gdn[0].split())
        print(
            "stop",
            hashlib.sha256(b",".join(ids)).hexdigest(),
            [x.split()[:9] for x in self.lines if x.startswith(b"DONE ")],
            flush=True,
        )
        check(
            self.digests
            == {
                "edges": "dc9ff87cf6b8b0e8047f06b6b7988353f4d638569fd9686e26f3c4506b52b84d",
                "routes": "5a8e108ecaf5f35856f04250af366d50e92188e81ef2619156f5ed2d386d5e6f",
                "windows": "d3aa8ae5165e93daa4290663034d7088bd0c7665edbc9738e3daf5a5959ec133",
                "tokens": "b1f9c2b92ef1f4970baf0033df5bcfed43a914cf1596607150f5b3efd1a6885d",
                "gdn": "661646e0968f160cf691657f13b98547502c42023caf4ff84b9ec35dc0850804",
            },
            "mapped reference digests",
        )
        return data


def report(session):
    fd = session.log.fileno()
    size = os.fstat(fd).st_size
    tail = os.pread(fd, min(size, 2 << 20), max(0, size - (2 << 20)))
    for row in tail.splitlines():
        if (
            row.startswith(b"ROWVDIFF ")
            or row.startswith(b"ROWVEDGE ")
            and (b"3ec812b6" in row or b"3f832ccd" in row or b"be2c3cb2" in row or b"be94497c" in row)
        ):
            print(row[:200], flush=True)
    for tag in (
        b"ROWVALUE",
        b"ROWVEDGE",
        b"ROWVMAP",
        b"ROWVDIFF",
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


def edges(data, full, long, observed):
    lines = re.findall(rb"^ROWVEDGE (.*)$", data, re.M)
    maps = re.findall(rb"^ROWVMAP (.*)$", data, re.M)
    count = 160 if long else 20
    check(
        len(lines) == count
        and len(maps) == count * full
        and b"ROWVDIFF" not in data
        and b"ROWVALUE_DIFF" not in data,
        "all mirror launches",
    )
    cells = []
    for call, line in enumerate(lines, 1):
        which, mode, *word = line.split()
        check(
            int(which) == call and int(mode) == full and len(word) == 6 and word[::2] == word[1::2],
            "D2H heads",
        )
        check(all(re.fullmatch(rb"[0-9a-f]{8}", x) for x in word), "edge words")
        cells.append(b" ".join(word[::2]))
        if full:
            tag, ok, *mirror = maps[call - 1].split()
            check(int(tag) == call and int(ok) == 1 and mirror == [word[0]] * 4, "ABBA device mirrors")
    value = hashlib.sha256(b"\n".join(cells)).hexdigest()
    print("edges", full, len(cells), value, flush=True)
    if long:
        check(
            value == "4ede45de82b5ee1d8269f7919417e5d94f1eadaa612f652c2b0d1e3f75d91db4",
            "earlier mapped probe control",
        )
    if long:
        print("neighbours", cells[44:49], flush=True)
        for tag in (b"3ec812b6", b"3f832ccd", b"be2c3cb2", b"be94497c"):
            print(
                "prior", tag, [j + 1 for j, cell in enumerate(cells) if cell.split()[0] == tag], flush=True
            )
    check(value == observed.setdefault(("edges", long), value), "call edges vary across workers")


def bounded(_work, ids, overlay, *, long, early, observed, full):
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
    child["STRATA_ROW_VALUE_MIRROR"] = str(full)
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
                    result, data, _ = cold.cold(
                        Evidence(session, observed), cold.request(), profile, True, (16384, 16380)
                    )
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
                edges(boot + data, full, long, observed)
            except BaseException:
                report(session)
                raise
    guard()


def validate(run):
    observed = {}
    for digit in "10010110":
        long, early, full = True, int(digit), 0
        t = int(time.time())
        try:
            run(live.packed.ORIGINAL, test=bounded, long=long, early=early, observed=observed, full=full)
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
        print("validated", long, early, full, flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("controlled PP check")

    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(10800)
        guard()
        if os.environ.get("STRATA_ROW_START_VERIFY") == "1":
            print("value identity", REVISION, PRODUCTS, flush=True)
        else:
            live.main(validate)
        signal.alarm(0)
