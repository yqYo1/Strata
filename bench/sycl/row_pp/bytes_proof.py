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
import bytes_build as build
import dual_unit as unit
import pp_link
import pp_cold as cold
import live_mixed as live
from dual_unit import ROOT, LOCK, check
from row_pp.residency import ColdProfile

FILES = build.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in (Path(__file__), Path(cold.__file__))
)


REVISION = "83afd0789851974e162da1c23b4804d05cfb4f62"
PRODUCTS = {
    "prefill.cpp": [538241, "0d584700ac7aa2398f42eb25424ba0220ba330bf91f92dff53aba6cd7d4b0187"],
    "prefill.o": [1493608, "c127b9e90281a884f43ff14dc2143b619750726f00033f0ad29371ae59b785e8"],
    "qsa_prompt_attn_esimd.dp.cpp": [
        52695,
        "c16bf728075f6828dc1f586f9fee3a20eae78b5f6baca970801e9c7f6b531705",
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        958336,
        "7673148b884e73b18f7e6cb66cbdc44fd040fdd43947b35401e87d25c1e15492",
    ],
    "strata": [169954112, "d5d1964862ba19b4961906f90ef28b72386f518c8bf3d31edb8570e833f5a983"],
}


def work():
    return Path(os.environ["STRATA_ROW_BYTES"]).resolve(strict=True)


def shape_proof(data, expected, enabled):
    shapes = live.numbers(data, rb"^ROWPVSHAPE (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    check(
        len(shapes) == data.count(b"ROWPVSHAPE ") == (len(expected) if enabled else 0),
        "PP tile coverage",
    )
    totals = {}
    for request, entry in zip(expected if enabled else (), shapes, strict=True):
        layer, pos, rows, lo, hi, fast, slow, tail = entry
        check((layer, pos, rows) == request[-3:], ("tile extent", entry))
        first, last = min(pos + 1, 2051), min(pos + rows, 2051)
        check((lo, hi) == (first, last), ("selection width", entry))
        widths = range(pos + 1, min(2051, pos + rows) + 1)
        dense = len(widths)
        sparse = rows - dense
        all_tiles = 68 * sparse + sum(((w + 127) // 128) * 4 for w in widths)
        dense_fast = sum(w // 32 for w in widths)
        with_padding = sparse + sum(w % 128 != 0 for w in widths)
        check(
            fast + slow == all_tiles
            and dense_fast <= fast <= dense_fast + sparse * 64
            and tail == with_padding,
            ("eligible four-cell loads", entry),
        )
        bucket = totals.setdefault((pos, rows), [0, 0, 0, 0])
        for j, number in enumerate((1, fast, slow, tail)):
            bucket[j] += number
    for (pos, rows), (layers, fast, slow, tail) in totals.items():
        check(layers == 10 and slow > 0 and fast > 0, ("tile mix", pos, rows, fast, slow))
        print("PV tiles", pos, rows, layers, fast, slow, tail, flush=True)


def coverage(data, mask, full, windows, *, steps=False):
    tags = live.numbers(data, rb"^ROWBYTES (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)$")
    checked = live.numbers(data, rb"^ROWBYTEOK (\d+) (\d+) (\d+) (\d+)$")
    want = []
    proof = []
    pos = 0
    for rows in windows:
        for layer in range(3, 40, 4):
            for i in range(0, rows, 2048):
                n = min(2048, rows - i)
                want.append((mask, mask, full, layer, pos + i, n))
                if full:
                    proof.append((layer, pos + i, n * 4096, ((pos + i + n + 3) // 4) * 1024))
        pos += rows
    shape_proof(data, want, steps and full)
    print(
        "byte coverage",
        mask,
        full,
        len(tags),
        sum(t[5] for t in tags),
        sum(t[2] for t in checked),
        sum(t[3] for t in checked),
        hashlib.sha256(repr((tags, checked)).encode()).hexdigest(),
        flush=True,
    )
    check(
        tags == want and len(tags) == data.count(b"ROWBYTES ") and b"ROWBYTEDIFF" not in data,
        ("PP dispatch", tags[:2], tags[-2:]),
    )
    check(checked == proof and len(checked) == data.count(b"ROWBYTEOK "), ("PP edges", checked[-2:]))


def check_modes(path, products):
    # Include the device TU itself. A packed-only observer has the same
    # command line as the trial but links the original QSA object.
    name = pp_link.QSA.name
    expected = {"prefill.cpp", "prefill.o", name, pp_link.QSA.with_suffix(".o").name, "strata"}
    check(set(products) == expected, "need dedicated attention and prefill units")
    source = (path / name).read_text()
    caller = (path / "prefill.cpp").read_text()
    check(
        "choice(option(\"STRATA_ROW_PP_E2M1\", '7'))" in caller
        and "row_bytes_pass.attend(qsa_trial," in caller
        and "output, n, variant(mask)" in caller
        and "slab check only" not in caller
        and all(
            source.count(f"launch<2, 2, true, {v}>(*st, b, nb);") == 1
            for v in (1, 33, 65, 97, 5, 37, 69, 101)
        ),
        "incomplete QSA byte worker",
    )


def guard():
    unit.validate(FILES)
    build.identity(work(), REVISION, PRODUCTS)
    check_modes(work(), PRODUCTS)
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
                "routes": "5a8e108ecaf5f35856f04250af366d50e92188e81ef2619156f5ed2d386d5e6f",
                "windows": "d3aa8ae5165e93daa4290663034d7088bd0c7665edbc9738e3daf5a5959ec133",
                "tokens": "b1f9c2b92ef1f4970baf0033df5bcfed43a914cf1596607150f5b3efd1a6885d",
                "gdn": "661646e0968f160cf691657f13b98547502c42023caf4ff84b9ec35dc0850804",
            },
            "reference digests",
        )
        return data


def report(session):
    fd = session.log.fileno()
    size = os.fstat(fd).st_size
    tail = os.pread(fd, min(size, 2 << 20), max(0, size - (2 << 20)))
    for tag in (
        b"ROWBYTE",
        b"ROWREAD ",
        b"ROWUPLOAD ",
        b"Q4QSA ",
        b"ROWCOPY ",
        b"STATE_HASH",
        b"stall report",
    ):
        matched = [line[:200] for line in tail.splitlines() if tag in line]
        print(tag, len(matched), matched[-3:], flush=True)


def bounded(_work, ids, overlay, *, long, mask, observed, full, protocol=None):
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "regular overlay")
    validate_worker = guard if protocol is None else protocol.guard
    validate_worker()
    cap = (work if protocol is None else protocol.work)()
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
    child["STRATA_DECODE_TIMING"] = "1"
    option = "STRATA_ROW_PP_E2M1" if protocol is None else protocol.OPTION
    check(option not in child and option + "_CHECK" not in child, "PP override")
    child[option] = str(mask)
    products = getattr(protocol, "product_coverage", None)
    planes = 8 if products and full else 7
    if products:
        check(child["STRATA_ROW_PLANES"] == "7", "PP product baseline")
        child["STRATA_ROW_PLANES"] = str(planes)
    else:
        child[option + "_CHECK"] = str(full)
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
                        Evidence(session, observed), cold.request(), profile, True, (16384, 16380), planes=planes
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
                    live.cold_pp(profile, data, 4096, planes == 8, True)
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
                lengths = (16384, 16380) if long else (4096,)
                if products:
                    products(boot + data, mask, planes, lengths, observed)
                else:
                    coverage(boot + data, mask, full, lengths, steps=protocol is not None)
                    if protocol is not None and hasattr(protocol, "shift_coverage"):
                        protocol.shift_coverage(boot + data, full, lengths)
                taps(boot + data, first)
            except BaseException:
                report(session)
                raise
    validate_worker()


def validate(run, *, protocol=None):
    observed = {}
    order = ((False, 7, 1), (True, 7, 1), (True, 0, 0), (True, 7, 0), (True, 3, 0))
    for long, mask, full in (order if protocol is None else protocol.ORDER):
        t = int(time.time())
        try:
            run(live.packed.ORIGINAL, test=bounded, long=long, mask=mask, observed=observed, full=full,
                protocol=protocol)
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
        print("validated", long, mask, full, flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("controlled PP check")

    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(10800)
        guard()
        if os.environ.get("STRATA_ROW_BYTES_VERIFY") == "1":
            print("bytes identity", REVISION, PRODUCTS, flush=True)
        else:
            live.main(validate)
        signal.alarm(0)
