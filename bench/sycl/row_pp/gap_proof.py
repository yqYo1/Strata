"""Exercise the real serial worker with the TG gap closed or open."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gap_build as build
from gap_build import LOCK, ROOT, check, control, pp_link, unit
import live_session as turns
import reserve_probe as room
from pp_cold import live
import pp_cold as cold
from row_pp.residency import ColdProfile

REVISION = "4be058fb890af3e24abe79f2bf4bdc40ccec889e"
PRODUCTS = {
    "generate.cpp": [
        1039015,
        "5efca8f7f9ed34a97ce4cb40bdc7b72106ca4d3a0bb6cf8bce68d933406b4bd1"
    ],
    "generate.o": [
        2454456,
        "7d97dd1802da774ddd173e6ca687d3a1680c4602a891db0a066793d34e41954a"
    ],
    "pool.cpp": [
        96177,
        "8dbf49172316453640195eb76fa0428fa6b424591667d3b69f63472ee006f937"
    ],
    "pool.o": [
        280888,
        "a52949a9cbd7dafd7fa6e06c5d1ef9c9e9f99b812547bab9c6bc988c53db30ea"
    ],
    "strata": [
        172706952,
        "4bceb56588eff3882112d702af9a5336d595c0950719608cb01f3e88b30b15ca"
    ]
}
WIDTHS = set(range(1, 9))
MODES = (-1, 0, 1)
OPTION = "STRATA_ROW_TG_GAP"
FILES = tuple(str(Path(p).resolve().relative_to(ROOT)) for p in
              (__file__, cold.__file__, room.__file__, turns.__file__))
# -2 is the separate executable that the new worker was linked against.
OLD = -2


def work():
    return Path(os.environ["STRATA_ROW_GAP_WORKER"]).resolve(strict=True)


def guard(full=False):
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    control.guard(full=full)
    build.identity(work(), REVISION, PRODUCTS, render_all=full)
    check(work() != control.work(), "distinct workers")


def configure(mode, target):
    args, child = cold.arguments(target, True)
    control.proof.base.fitted.configure(args, child, 2, 5, False, expected=target)
    check(mode in (OLD, *MODES) and not any(k.startswith((OPTION, "STRATA_ROW_PP_MIX",
          "STRATA_ROW_TG_", "STRATA_POOL_SPIN_US", "STRATA_DIAG_POOL", "STRATA_ROW_PP_HISTORY", "STRATA_SYCL_QSA_CHUNK_DOWN",
          "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED", "STRATA_FOLLOW")) for k in child),
          "serial options")
    child.update(STRATA_ROW_PP_MIX="3", STRATA_ROW_PP_MIX_CHECK="0",
                 STRATA_ROW_TG_VICTIMS="1", STRATA_ROW_TG_RANK="0", STRATA_ROW_PP_HISTORY="0",
                 STRATA_ROW_CHECK_SLOTS="1")
    if mode >= 0:
        child[OPTION] = str(mode)
    check(child["STRATA_ROW_REPORT"] == "1" and "STRATA_ROW_EMPTY" not in child and
          "STRATA_ROW_SHORT" not in child, "row controls")
    check("STRATA_ROW_SKIP_Q8" in child and child["STRATA_SH_STREAM"] == "0" and
          "STRATA_QFUSE" not in child and "STRATA_VERIFY_QDEDUP" not in child and
          args[0] == target / "strata" and
          child["UR_ENABLE_LAYERS"] == "UR_LAYER_PARAMETER_VALIDATION" and
          child["STRATA_ROW_WORDS"] == "2" and child["STRATA_TRACE"] == "1" and
          child["EnableDirectSubmission"] == "0" and child["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1",
          "safety controls")
    return args, child


def gaps(data, mode, expected, *, cover=False):
    raw = re.findall(rb"^ROWTGGAP (.+)$", data, re.M)
    check(len(raw) == data.count(b"ROWTGGAP") == (len(expected) if mode >= 0 else 0),
          "TG gap count")
    if mode < 0:
        return []
    visits = []
    for line, n in zip(raw, expected, strict=True):
        fields = line.split()
        check(len(fields) == 11 and all(i.isdigit() for i in fields), "gap fields")
        m, w, rounds, intervals, entered, unexpected, *arrivals = map(int, fields)
        check(m == mode and w == rounds == n and n > 0 and intervals == mode*n and
              entered == sum(arrivals) and max(arrivals) <= intervals and unexpected == 0,
              ("worker rest", line, n))
        if cover:
            check(min(arrivals)*5 >= intervals*4, ("arrival coverage", line))
        visits.append(tuple(map(int, fields)))
    print("gaps", mode, *visits, flush=True)
    return visits


def reader_test():
    one = b"ROWTGGAP 1 10 10 10 49 0 10 10 9 10 10\n"
    check(gaps(one, 1, [10], cover=True)[0][4] == 49, "arrival sum")
    for bad in (b"", one + one, one.replace(b"49", b"50"), one.replace(b"0 10", b"1 10"),
                one.replace(b"49", b"47").replace(b" 9 ", b" 7 "), one.replace(b"9 ", b"9 x ")):
        try:
            gaps(bad, 1, [10], cover=True)
        except RuntimeError:
            continue
        raise RuntimeError("invalid arrival report accepted")


def digest(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def small(session, ids, fd, mode):
    # Every short request has a different first ID. Verify first-use and
    # previously captured widths on either side of a longer generation.
    observations = []
    for i, (width, limit) in enumerate(((1, 1), (3, 1), (2, 1), (4, 1), (4, 8), (3, 1), (1, 1))):
        tokens = [50017+i, *ids[-width:]]
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        target, frame = turns.generation(session, tokens, 0, limit)
        steps = room.widths(frame)
        check(steps[0] == width and steps[1] == 1 and
              re.findall(rb"^ROWREAD (.*)$", frame, re.M) == [f"0 {width} verify".encode()]
              and b"ROWOWNERS " not in frame, ("short PP route", steps, width))
        gaps(frame, mode, [len(steps)-1])
        scores = os.pread(fd, sum(steps[1:])*248320*4, 0)
        check(os.fstat(fd).st_size == len(scores) == sum(steps[1:])*248320*4, "score extent")
        routes = re.findall(rb"^Q4 routes (.*)$", frame, re.M)
        obs = target, steps, routes, hashlib.sha256(scores).hexdigest()
        print("short", mode, i, steps, obs[-1], digest(obs), flush=True)
        observations.append(obs)
    return observations


def victim_records(frame):
    # Distinguish the FIFO totals from the G25 layer events. The pinned
    # row_service reader predates the FIFO and prefix-matches ROWVICTIM.
    # This cold request has 50 windows. Activation requires 64.
    summary = re.findall(rb"^ROWVICTIMS.*$", frame, re.M)
    check(summary == [b"ROWVICTIMS 1 50 0 0 0 0 0 0 0 0 0 0"] and
          frame.count(b"ROWVICTIMS") == 1, ("cold FIFO totals", summary))
    return frame.replace(summary[0] + b"\n", b"", 1)


class ColdExchange:
    def __init__(self, session):
        self.read = session.read
        self.session = session

    def frame(self):
        return victim_records(self.session.frame())


def check_reader():
    batch = b"Q4 swaps 1\nROWVICTIM 12\nQ4 swap 5 32 7 41 1939456\n"
    total = b"ROWVICTIMS 1 50 0 0 0 0 0 0 0 0 0 0\n"
    check(cold.exchange_pairs(victim_records(batch + total)) == [(b"12", b"5")],
          "layer exchange with FIFO")
    for bad in (batch, batch + total*2, batch + total.replace(b"50", b"51"),
                batch.replace(b"ROWVICTIM 12", b"ROWVICTIM 12x") + total,
                batch.replace(b"Q4 swaps 1", b"Q4 swaps 2") + total):
        try:
            cold.exchange_pairs(victim_records(bad))
        except RuntimeError:
            continue
        raise RuntimeError("invalid exchange trace accepted")


def full(session, profile, mode):
    wire = cold.request()
    state, frame, _ = cold.cold(ColdExchange(session), wire, profile, True, (32764,))
    control.proof.base.fitted.coverage(frame, 2, 5, False, 32764)
    control.proof.counts(frame, 3, False, [(0, 32764)])
    check(hashlib.sha256(state[1]).hexdigest() ==
          "7b331d2a4e203aa960adbe2a973361eb243bdf698b9eab10bcdaa034dd6d481e", "GDN reference")
    steps = room.widths(frame)
    print("width histogram", [steps[1:].count(n) for n in range(1, 9)], flush=True)
    check(steps[0] == 4 and sum(steps[1:]) == 201 and
          [steps[1:].count(n) for n in range(1, 9)] == [2, 16, 6, 8, 7, 1, 4, 6],
          "requested verifier widths")
    check(set(steps[1:]) == WIDTHS, "active widths")
    gaps(frame, mode, [len(steps)-1], cover=True)
    after = []
    tokens = list(map(int, wire.split()[-1].split(",")))
    for n in (3, 1, 2, 4, 5, 6, 7, 8):
        target, step = turns.generation(session, [50027+n, *tokens[1:n+1]], 0, 1)
        check(room.widths(step) == [n, 1] and
              re.findall(rb"^ROWREAD (.*)$", step, re.M) == [f"0 {n} verify".encode()],
              "post-decode prompt graph")
        gaps(step, mode, [1])
        after.append((target, re.findall(rb"^Q4 routes (.*)$", step, re.M)))
    print("model", mode, digest(state), digest(after), flush=True)
    return state, after


def vocabulary(fd, mode):
    # First 201 rows are the full TG verifier output, followed by one
    # TG row on each of eight prompt re-entry requests. Read scores in
    # fixed rows, comparing the entire vocabulary including rejected rows.
    n = 248320 * 4
    check(os.fstat(fd).st_size == 209 * n, "full logit extent")
    result = []
    total = hashlib.sha256()
    for i in range(209):
        slab = os.pread(fd, n, i * n)
        check(len(slab) == n, "short logit row")
        total.update(slab)
        result.append(hashlib.sha256(slab).digest())
    print("scores", mode, len(result), total.hexdigest(), flush=True)
    return result


def probe(_, ids, overlay, *, mode, short, raw=False):
    check(not raw or (not short and mode in MODES), "raw policy")
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "input assets")
    target = control.work() if mode == OLD else work()
    args, child = configure(mode, target)
    profile = ColdProfile(live.PROFILE)
    print("score proof" if raw else "model proof", mode, short, target, flush=True)
    with os.fdopen(os.memfd_create("tg-verify"), "w+b") as buf:
        fds = (buf.fileno(),) if short or raw else ()
        if fds:
            child["STRATA_ROW_CHECK_LOGITS_FD"] = str(buf.fileno())
        with live.worker(args, child, fds) as (session, startup):
            pp_link.public.boot(startup, profile)
            try:
                result = (small(session, ids, buf.fileno(), mode) if short
                          else full(session, profile, mode))
                if raw:
                    result = result, vocabulary(buf.fileno(), mode)
            except BaseException:
                data = os.pread(session.log.fileno(), 4096, max(0, session.log.tell()-4096))
                print("worker tail", data.decode(errors="replace")[-640:], flush=True)
                raise
    guard()
    return result


def compare(run):
    for short in (True, False):
        original = None
        for mode in (OLD, *MODES):
            observed = run(live.packed.ORIGINAL, test=probe, mode=mode, short=short)
            if original is None:
                original = observed
            check(observed == original, ("serial differential", short, mode))
            print("verified", short, mode, digest(observed), flush=True)
    baseline = None
    for mode in (*MODES, 1):
        observed, scores = run(live.packed.ORIGINAL, test=probe, mode=mode, short=False,
                               raw=True)
        check(observed == original, ("score run changed model state", mode))
        if baseline is None:
            baseline = scores
        for i, (actual, wanted) in enumerate(zip(scores, baseline, strict=True)):
            check(actual == wanted, ("vocabulary mismatch", mode, i))
        print("verified logits", mode, digest(observed), digest(scores), flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG rest parity")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(7800)
        check_reader()
        reader_test()
        guard(full=True)
        live.main(compare)
        guard(full=True)
        signal.alarm(0)
        print("TG rest proof complete", flush=True)
