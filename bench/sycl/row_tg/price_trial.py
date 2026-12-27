"""Diagnostic only. Do not apply the truncating arms to service requests."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "row_pp"))
import price_analysis as analysis
import price_build as build
import dual_unit as unit
import dual_http as public
import dual_suite as clients
from price_build import check
from run import ROOT, LOCK, git
import row_long

REVISION = "f6e768b5f21b3cce0409be18b12418d307affd64"
PRODUCTS = {
    "generate.cpp": [1034247, "df0099122c236834a0cabd7d3cb41396889a9fcafe364078dc2437097f883250"],
    "generate.o": [2418672, "f738146ba3d68a6b7e774e22b29aaa396d5106118081da96a0686c27afab3b1f"],
    "strata": [167967096, "84c4dd3f88b0bd9fceff3f9e1961e0d7d5e2c8dfc70d6db59393c95523b4dcd6"],
}


class Probe:
    def __init__(self, mode):
        self.worker = Path(os.environ["STRATA_ROW_PRICE_BUILD"]).resolve(strict=True)
        self.mode = mode

    def verify(self):
        clients.verify_clients()
        unit.identity(self.worker, REVISION, PRODUCTS, build.FILES)
        check((self.worker / "generate.cpp").read_text() == build.render(), "price render")
        for p in (Path(__file__), Path(analysis.__file__), Path(row_long.__file__)):
            path = p.resolve()
            check(
                git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))) == path.read_bytes(),
                path,
            )

    def configure(self, args, child):
        self.verify()
        check(
            self.mode in range(4) and "--adapt-every" not in args and "STRATA_ROW_KEEP_FIRST" not in child,
            "width controls",
        )
        args[0] = self.worker / "strata"
        child.update(
            STRATA_ROW_TG_PRICE=str(self.mode), STRATA_DECODE_TIMING="1", STRATA_QWEN4_DECODE_EXCHANGE="1"
        )
        if self.mode >= 2:
            args += ["--adapt-every", "0"]
            child["STRATA_ROW_KEEP_FIRST"] = "1"


def trial(_, ids, overlay, *, task, mode, reference):
    check(overlay == public.live.packed.ORIGINAL and task in ("summary", "ja"), "price task")
    probe = Probe(mode)
    work = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)

    def request(proc, key, pid, model):
        # Compare the actual answer on every arm. The deliberate truncation
        # changes draft acceptance and the number of calls, not the output.
        pairs = {}
        before = clients.load_counters(pid)
        row = row_long.measure(
            public.api,
            public.http.route,
            check,
            proc,
            key,
            pid,
            model,
            task,
            qk=mode < 2,
            fingerprints=pairs,
            model_id="original",
        )
        clients.pressure(before, clients.load_counters(pid))
        length, thought, _, _, thinking, answer = pairs["original", task]
        signature = (length, thought, thinking, answer)
        check(reference.setdefault(task, signature) == signature, "different completion")
        return row

    def review(data, profile, row):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR |OVERFLOW",
                data,
                re.I | re.M,
            ),
            "engine health",
        )
        plans, sweeps = public.prefill(data, profile, 16384)
        check(
            len(plans) == 1
            and plans[0][:4] == (1, 32765, 16384, 2048)
            and [s[1] for s in sweeps] == [16384, 16381],
            "prefix execution",
        )
        row_long.reconcile(data, row, check, reserve=0)
        if mode < 2:
            row_long.decode_report(data, row, check)
        else:
            check(re.findall(rb"^Q4 decode exchange slots=(\d+)", data, re.M) == [b"0"], "exchange in pair")
        windows = analysis.read(data, row, mode, check)
        return row["decode_ms"], windows

    return public.drive(work, overlay, 16384, request, review, instrument=probe, kv_summary=True)


def main():
    check(REVISION and PRODUCTS, "pinned measurement")
    reference = {}

    def suite(run):
        def sample(mode):
            print("probe", task, mode, flush=True)
            return run(public.live.packed.ORIGINAL, test=trial, mode=mode, task=task, reference=reference)

        # Summary closed separately. Balance both observer orders on the
        # Japanese diagnostic. Do not select a subset after observing costs.
        task = "ja"
        order = (0, 1, 1, 0, 1, 0, 0, 1)
        natural = [sample(mode) for mode in order]
        observed = [row for mode, row in zip(order, natural, strict=True) if mode]
        control = [row for mode, row in zip(order, natural, strict=True) if not mode]
        baseline = [x.key() for x in observed[0][1]]
        check(all(baseline == [x.key() for x in r[1]] for r in observed[1:]), "observer replay")
        print("observer", task, [a[0] for a in natural], flush=True)
        check(sum(t for t, _ in observed) <= 1.02 * sum(t for t, _ in control), "observer cost")
        print("warm natural ms/token", [analysis.calibrate(x[1], check) for x in observed], flush=True)
        full, short, short2, full2 = [sample(m) for m in (2, 3, 3, 2)]
        check([x.key() for x in full[1]] == [x.key() for x in full2[1]], "paired replay")
        for a, b in ((full, short), (full2, short2)):
            print("matched", task, a[0], b[0], flush=True)
            analysis.pair(a[1], b[1], check)

    public.live.main(suite)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("bounded TG width diagnostic")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(13000)
        main()
        signal.alarm(0)
