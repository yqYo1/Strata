"""Estimate how much CPU service is visible to the GPU on one fixed request."""

import fcntl
import hashlib
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tg_exposure_build as build
import fitted_proof as fitted
import bytes_time as linear
from bytes_time import LOCK, ROOT, check, git, public
from tg_exposure_build import unit
sys.path.insert(0, str(HERE.parent))
import row_monitor as monitor

OPTION = "STRATA_ROW_TG_EXPOSURE"
FILE = "STRATA_ROW_TG_FILE"
LIMIT = 269396
SIZE = LIMIT * (16 + 2 * 8192)
FIXED = fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW
FROZEN = FIXED | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL
FILES = tuple(dict.fromkeys(fitted.FILES + tuple(
    str(Path(m.__file__).resolve().relative_to(ROOT))
    for m in (fitted, linear, monitor, monitor.row_long, monitor.mixed, sys.modules[__name__])
)))
REVISION = "e167d1b0804dce0e1784e4e462a50e9027544720"
PRODUCTS = {
    "engine_host.cpp": [
        14926,
        "151990ec68af2fbb33dada280adc7646aac5e383f49fdeba08272bf6e38ce678"
    ],
    "engine_host.o": [
        128448,
        "2d41663d4c634bbb2879e4dd2b128b07e5ace6b6991372355ace12479b9c1dde"
    ],
    "generate.cpp": [
        1036729,
        "ac6c0b8fd74dd1cd7ad1634e215b0969f966763bc033f0abbeb6d5a1b1f89477"
    ],
    "generate.o": [
        2438432,
        "8b657b7b9811ceab3b9fdae2f29b10152394ebbbee751cea0df209c5baba64ca"
    ],
    "prefill.cpp": [
        551241,
        "858ee332d4e014fc5fda3d1f6cb6528ba8d3239b6f1b251663d950988ffa146d"
    ],
    "prefill.o": [
        1555328,
        "255dd5e842aef5a64077e1eeabd2c05c23909c11357a44000d0f2b9dc9078ad5"
    ],
    "qsa_prompt_attn_esimd.dp.cpp": [
        63082,
        "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"
    ],
    "qsa_prompt_attn_esimd.dp.o": [
        1362832,
        "de9cffc12174fc52d23628ad77d478b53b8ea0be93dc9b88af7298339b1d64bf"
    ],
    "strata": [
        172477240,
        "14f300549d4c0c83e181503f820bea6dec22256b6222b943644fc6e116041dde"
    ]
}


def work():
    return Path(os.environ["STRATA_ROW_EXPOSURE"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)
    fitted.shift.verify_dispatch(work())


def fingerprint(fd):
    check(os.fstat(fd).st_size == SIZE and fcntl.fcntl(fd, fcntl.F_GET_SEALS) == FROZEN, "sealed size")
    h = hashlib.sha256()
    for at in range(0, SIZE, 8 << 20):
        n = min(8 << 20, SIZE-at)
        data = os.pread(fd, n, at)
        check(len(data) == n, "short recording")
        h.update(data)
    return h.hexdigest()


class Stage(linear.Stage):
    protocol = sys.modules[__name__]
    option = OPTION
    levels = tuple(range(7))
    pp_lengths = (32765,)
    parts = None

    def __init__(self, mode, fd):
        super().__init__(mode)
        self.fd = fd

    def configure(self, args, child):
        super().configure(args, child)
        check(child[self.option] == str(self.mask) and FILE not in child and
              not {k for k in child if k in (
                  "STRATA_QWEN4_DECODE_EXCHANGE", "STRATA_ROW_POOL_CHECK", "STRATA_POOL_SPIN_US",
                  "STRATA_ROW_TG_POOL", "STRATA_ROW_TG_TAIL", "STRATA_QWEN4_DECODE_ROUTES"
              )}, "unexpected TG settings")
        fitted.configure(args, child, 2, 5, False, expected=work())
        child.update(STRATA_DECODE_TIMING="1", STRATA_QWEN4_DECODE_EXCHANGE="1")
        if self.mask:
            seals = FIXED if self.mask == 1 else FROZEN
            check(fcntl.fcntl(self.fd, fcntl.F_GET_SEALS) == seals and
                  os.fstat(self.fd).st_size == SIZE, "changed replay file")
            child[FILE] = f"/proc/{os.getpid()}/fd/{self.fd}"

    def evidence(self, data):
        fitted.coverage(data, 2, 5, False, 32765)
        line, = public.live.numbers(data, rb"^ROWEXPOSE" + rb" (\d+)"*16 + rb"$")
        print("exposure", *line, flush=True)
        m = self.mask
        check(data.count(b"ROWEXPOSE ") == 1 and not any(
            k in data for k in (b"ROWINPUTFAIL", b"ROWOUTPUTFAIL", b"ROWPOOL ", b"ROWTGPOOL ")
        ), "service validation")
        check(tuple(line[:8]) == (m, 906, 34601, 211375, LIMIT, LIMIT if m >= 2 else 0,
                                  LIMIT if m == 1 else 0, LIMIT if m == 2 else 0), "service counts")
        p, q = tuple(line[10:13]), tuple(line[13:16])
        check(all(0 < x <= y <= z for x, y, z in (p, q)) and
              tuple(a+b for a,b in zip(p, q)) == tuple(line[2:5]), "partition")
        if Stage.parts is None:
            check(m == 1, "capture first")
            Stage.parts = p, q
        check((p, q) == Stage.parts, "different CPU assignment")
        calls, _, rows = {4:p, 5:q, 6:line[2:5]}.get(m, (0,0,0))
        check(tuple(line[8:10]) == (calls, rows), "replayed wrong rows")

    def decode(self, data, row):
        linear.row_long.decode_report(data, row, check, subchunk=True)


def series(run, fd):
    clocks = []
    for k, mode in enumerate((1, 2, 0, 3, 4, 5, 6, 6, 5, 4, 3, 0)):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 2300, "remaining time")
        print("start exposure", k, mode, flush=True)
        stage = Stage(mode, fd)
        t = time.monotonic()
        pp, tg = run(public.live.packed.ORIGINAL, test=monitor.trial, task="summary",
                     observed=0, work=linear.pp_link.CAPACITY, instrument=stage)
        stage.verify()
        check(pp > 0 and tg > 0, "response clocks")
        print("finished exposure", k, mode, pp, tg, time.monotonic()-t, flush=True)
        if mode == 1:
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, FROZEN)
            witness = fingerprint(fd)
            print("sealed bytes", SIZE, witness, flush=True)
        if mode == 2:
            check(witness == fingerprint(fd), "audit identity")
        clocks.append(tg)
    check(witness == fingerprint(fd), "recording changed")
    control = clocks[2] + clocks[-1]
    ratio = (clocks[3]+clocks[-2])/control
    valid = (max(clocks[2],clocks[-1])/min(clocks[2],clocks[-1]) <= 1.05 and
             max(clocks[3],clocks[-2])/min(clocks[3],clocks[-2]) <= 1.05 and 0.95 <= ratio <= 1.05)
    print("host overhead", ratio, valid, flush=True)
    for m in (4, 5, 6):
        print("exposed ms", m, clocks[3]-clocks[m], clocks[-2]-clocks[13-m], flush=True)


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("host overlap experiment")

    check(len(sys.argv)==2 and monitor.public is public, "controller inputs")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(16200)
        guard()
        monitor.verify()
        fd = os.memfd_create("strata-host-service", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        try:
            os.fchmod(fd, 0o600)
            os.posix_fallocate(fd, 0, SIZE)
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, FIXED)
            public.live.main(lambda run: series(run, fd))
        finally:
            os.close(fd)
        guard()
        signal.alarm(0)
        print("host diagnostic complete", flush=True)
