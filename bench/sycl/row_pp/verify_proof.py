"""Compare prefill and generation captures on the original and isolated QSA workers."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_build as build
from verify_build import LOCK, ROOT, check, control, pp_link, unit
import live_session as turns
import reserve_probe as room
from pp_cold import live
import pp_cold as cold
from row_pp.residency import ColdProfile

REVISION = "be549f5cd13a7b0d8df612b6263fb20a521a8d43"
PRODUCTS = {
    "generate.cpp": [
        1038022,
        "a9f1f1767654e450d0847c3fec744d1f765aee8f6e70aa61491acffe7906133a"
    ],
    "generate.o": [
        2452712,
        "525270e0375fa0eaad17550303b39df127ddc12289d38332f2680cd9a02c1466"
    ],
    "qsa_decode_attn.dp.cpp": [
        21013,
        "f3c494e03c8824bf30becb1e24444c06c24a51a0d286f562954bf5bad3e43695"
    ],
    "qsa_decode_attn.dp.o": [
        325704,
        "3ffea64dd10c77ea895ac71e7bb4c472dbf0593ef5dfd67638285423d14d0d15"
    ],
    "strata": [
        173550080,
        "86c8ce4b8e5dfd1eb63ce76b7fa877f436dfc6e1ba95b40987f508bb7b422605"
    ],
    "verify.cpp": [
        279874,
        "14da25a3e1a264740b6ba81efb533c5ec2e4e4d274f764bbe723973bcc67692a"
    ],
    "verify.o": [
        952320,
        "6a2b518b9ddaeec9f6cbbb16abe29aa0c4ee9d7dd390d7e82c582f50a3cc8f5e"
    ]
}
OPTION = "STRATA_ROW_TG_QSA"
FILES = tuple(str(Path(p).resolve().relative_to(ROOT)) for p in
              (__file__, cold.__file__, room.__file__, turns.__file__))
# -2 is the separate executable that the new worker was linked against.
OLD = -2


def work():
    return Path(os.environ["STRATA_ROW_ATTENTION"]).resolve(strict=True)


def guard(full=False):
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    control.guard(full=full)
    build.identity(work(), REVISION, PRODUCTS, render_all=full)
    check(work() != control.work(), "distinct workers")


def configure(mode, target):
    args, child = cold.arguments(target, True)
    control.proof.base.fitted.configure(args, child, 2, 5, False, expected=target)
    check(mode in range(OLD, 10) and not any(k.startswith((OPTION, "STRATA_ROW_PP_MIX",
          "STRATA_ROW_TG_", "STRATA_ROW_PP_HISTORY", "STRATA_SYCL_QSA_CHUNK_DOWN",
          "STRATA_SYCL_QSA_VALUE8_K8_VEC", "STRATA_VERIFY_EAGER", "STRATA_VERIFY_STEPPED", "STRATA_FOLLOW")) for k in child),
          "serial options")
    child.update(STRATA_ROW_PP_MIX="3", STRATA_ROW_PP_MIX_CHECK="0",
                 STRATA_ROW_TG_VICTIMS="1", STRATA_ROW_TG_RANK="0", STRATA_ROW_PP_HISTORY="0",
                 STRATA_ROW_CHECK_SLOTS="1")
    if mode >= 0:
        child[OPTION] = str(mode)
    check(args[0] == target / "strata" and
          child["UR_ENABLE_LAYERS"] == "UR_LAYER_PARAMETER_VALIDATION" and
          child["STRATA_ROW_WORDS"] == "2" and child["STRATA_TRACE"] == "1" and
          child["EnableDirectSubmission"] == "0" and child["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1",
          "safety controls")
    return args, child


def capture(data, mode, base, tg):
    rows = live.numbers(data, rb"^ROWTGQSA (\d+) (\d+) (-?\d+) (\d+)$")
    ordinary = [int(n) for n in re.findall(rb"^ROWBASEQSA (\d+)$", data, re.M)]
    expected = [(t, mode, mode-2 if mode < 2 else (mode-2) & (6 if t == 1 else 7), 10)
                for t in sorted(tg)] if mode >= 0 else []
    print("capture", mode, ordinary, rows, flush=True)
    check(data.count(b"ROWTGQSA ") == len(rows) and sorted(rows) == expected and
          data.count(b"ROWBASEQSA ") == len(ordinary) and
          sorted(ordinary) == (sorted(base) if mode >= 0 else []),
          "generation and prompt capture ownership")


def digest(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def small(session, ids, fd, mode):
    # Every short request has a different first ID. Verify first-use and
    # previously captured widths on either side of a longer generation.
    observations, frames, base, tg = [], [], set(), set()
    for i, (width, limit) in enumerate(((1, 1), (3, 1), (2, 1), (4, 1), (4, 8), (3, 1), (1, 1))):
        tokens = [50017+i, *ids[-width:]]
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        target, frame = turns.generation(session, tokens, 0, limit)
        steps = room.widths(frame)
        check(steps[0] == width and steps[1] == 1 and
              re.findall(rb"^ROWREAD (.*)$", frame, re.M) == [f"0 {width} verify".encode()]
              and b"ROWOWNERS " not in frame, ("short PP route", steps, width))
        base.add(width)
        base.update(t for t in steps[1:] if t > 4)
        tg.update(t for t in steps[1:] if t <= 4)
        scores = os.pread(fd, sum(steps[1:])*248320*4, 0)
        check(os.fstat(fd).st_size == len(scores) == sum(steps[1:])*248320*4, "score extent")
        routes = re.findall(rb"^Q4 routes (.*)$", frame, re.M)
        obs = target, steps, routes, hashlib.sha256(scores).hexdigest()
        print("short", mode, i, steps, obs[-1], digest(obs), flush=True)
        observations.append(obs)
        frames.append(frame)
    capture(b"".join(frames), mode, base, tg)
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
    check(steps[0] == 4 and set(steps[1:]) >= {1, 2, 3, 4}, "requested verifier widths")
    frames = [frame]
    after = []
    tokens = list(map(int, wire.split()[-1].split(",")))
    for n in (3, 1, 2, 4):
        target, step = turns.generation(session, [50027+n, *tokens[1:n+1]], 0, 1)
        check(room.widths(step) == [n, 1] and
              re.findall(rb"^ROWREAD (.*)$", step, re.M) == [f"0 {n} verify".encode()],
              "post-decode prompt graph")
        frames.append(step)
        after.append((target, re.findall(rb"^Q4 routes (.*)$", step, re.M)))
    capture(b"".join(frames), mode, {1, 2, 3, 4, *steps}, {1, 2, 3, 4})
    print("model", mode, digest(state), digest(after), flush=True)
    return state, after


def probe(_, ids, overlay, *, mode, short):
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "input assets")
    target = control.work() if mode == OLD else work()
    args, child = configure(mode, target)
    profile = ColdProfile(live.PROFILE)
    print("model proof", mode, short, target, flush=True)
    with os.fdopen(os.memfd_create("tg-verify"), "w+b") as buf:
        fds = (buf.fileno(),) if short else ()
        if short:
            child["STRATA_ROW_CHECK_LOGITS_FD"] = str(buf.fileno())
        with live.worker(args, child, fds) as (session, startup):
            pp_link.public.boot(startup, profile)
            try:
                result = small(session, ids, buf.fileno(), mode) if short else full(session, profile, mode)
            except BaseException:
                data = os.pread(session.log.fileno(), 4096, max(0, session.log.tell()-4096))
                print("worker tail", data.decode(errors="replace")[-640:], flush=True)
                raise
    guard()
    return result


def compare(run):
    for short, order in ((True, (OLD, 9)), (False, (OLD, -1, 0, 1, 2, 3, 4, 6, 9))):
        original = None
        for mode in order:
            observed = run(live.packed.ORIGINAL, test=probe, mode=mode, short=short)
            if original is None:
                original = observed
            check(observed == original, ("serial differential", short, mode))
            print("verified", short, mode, digest(observed), flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("TG graph parity")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(7800)
        check_reader()
        guard(full=True)
        live.main(compare)
        guard(full=True)
        signal.alarm(0)
        print("TG graph proof complete", flush=True)
