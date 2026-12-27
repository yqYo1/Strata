"""Test DFlash2 gate/up and down projections exclusively in the serial decode block."""

import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "row_pp"))
import draft_build as build
import dual_suite as suite
from dual_suite import public, row_long, LOCK, ROOT, git, check
from pp_link import CAPACITY
import pp_cold as cold
import live_mixed as live
from row_pp.residency import ColdProfile

REVISION = "da8d533ebf130037921c3efd157949af8a9ce9e2"
PRODUCTS = {
    "dflash2.cpp": [58166, "f9c15c978051f41f2811ffe558064ec393abd68baf425a091b62579212fa9a05"],
    "dflash2.o": [372040, "fb27209e7d7aaa8300925ed827a2c7abe67b7e72d4774eaf249f0cdbc598ed92"],
    "strata": [168061720, "8620d4e662fd514c3e9e1ad568bea7c331241091b7e766beb087de45a26b0db4"],
}


class Window:
    def __init__(self, mode):
        self.work = Path(os.environ["STRATA_ROW_DGX"]).resolve(strict=True)
        check(mode in (0, 1, 2, 3) and self.work not in (CAPACITY, build.BASE), "draft TG")
        self.mode = mode

    def verify(self):
        for name in (__file__, cold.__file__, suite.__file__, row_long.__file__):
            path = Path(name).resolve()
            check(
                path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
                "graph controller",
            )
        build.identity(self.work, REVISION, PRODUCTS)

    def activate(self, args, child, audit=False):
        check(
            {k: v for k, v in child.items() if k.startswith("STRATA_ROW_PP_")}
            == {"STRATA_ROW_PP_ARENA": "1", "STRATA_ROW_PP_BRIDGE": "1", "STRATA_ROW_PP_BCS": "2"}
            and not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay"))
            and args[args.index("--pcie-frac") + 1] == "0"
            and args[args.index("--adapt-async") + 1] == "0"
            and child["STRATA_ROW_POOL"] == "4"
            and child["STRATA_SH_STREAM"] == "0",
            "fixed policy",
        )
        self.verify()
        check(
            child["STRATA_QWEN4_LM_MAX_W"] == "16384"
            and "STRATA_ROW_DRAFT_SPLIT" not in child
            and not any(
                s in child
                for s in (
                    "STRATA_DF2_TIMING",
                    "STRATA_ROW_DRAFT_AUDIT",
                    "STRATA_ROW_SHORT",
                    "STRATA_ROW_EMPTY",
                    "STRATA_ROW_TG_TAIL",
                )
            ),
            "PP width or TG specialization",
        )
        child.update(STRATA_ROW_DRAFT_SPLIT=str(self.mode))
        if audit:
            child["STRATA_ROW_DRAFT_AUDIT"] = "1"
        args[0] = self.work / "strata"

    def configure(self, args, child):
        check(args[0] == CAPACITY / "strata", "wrong API reference")
        self.activate(args, child)


def loaded(data, mode, audit):
    entries = re.findall(rb"^ROWDRAFTLOAD (\d+) (\d+) (\d+) (\d+) ([0-9.]+)$", data, re.M)
    (row,) = entries
    count = (10 if mode & 1 else 0) + (5 if mode & 2 else 0)
    values = tuple(map(int, row[:4]))
    print("weights", values, float(row[-1]), flush=True)
    check(
        values[:3] == (mode, count, count if audit else 0)
        and values[3] == 222647296
        and float(row[-1]) > 0
        and data.count(b"ROWDRAFTLOAD ") == 1,
        "weight conversion",
    )
    return values[3]


def witnesses(_, ids, overlay, *, mode):
    check(overlay == live.packed.ORIGINAL, "row model")
    select = Window(mode)
    args, child = cold.arguments(CAPACITY, True)
    select.activate(args, child, True)
    profile = ColdProfile(live.PROFILE)
    wire = cold.request()
    print("TG graph", mode, flush=True)
    with live.worker(args, child) as (session, boot):
        public.boot(boot, profile)
        size = loaded(boot, mode, True)
        caps = live.numbers(boot, rb"^ROWDRAFTCAP (\d+) (\d+)$")
        check(
            caps == [(n, mode) for n in range(1, 9)]
            and boot.count(b"ROWDRAFTCAP ") == 8
            and b"ROWDRAFTNEXT " not in boot,
            ("startup captures", caps),
        )
        print("draft graphs ready", caps, flush=True)
        result, data, _ = cold.cold(session, wire, profile, True, (16384, 16380))
        check(
            hashlib.sha256(result[1]).hexdigest()
            == "7b331d2a4e203aa960adbe2a973361eb243bdf698b9eab10bcdaa034dd6d481e",
            "30-layer GDN reference",
        )
        windows = result[-1][0]
        expected = [w[4] for w in windows[:-1]]
        check(
            b"ROWDRAFTCAP " not in data and all((n, mode) in caps for n in expected),
            "draft must replay its startup graph",
        )
        raw = re.findall(rb"^ROWDRAFTNEXT ([0-9 ]+)$", data, re.M)
        check(len(raw) == len(expected) == 49 and len(raw) == data.count(b"ROWDRAFTNEXT "), "draft count")
        for width, item in zip(expected, raw, strict=True):
            nums = list(map(int, item.split()))
            check(
                len(nums) == 16
                and nums[:2] == [width, 7]
                and max(nums[2::2]) < 248320
                and max(nums[3::2]) <= 0x3F800000,
                "candidate shape",
            )
        print("candidates", len(raw), hashlib.sha256(b"\n".join(raw)).hexdigest(), caps, flush=True)
    select.verify()
    return result, size, raw


def compare(run):
    first = None
    for mode in range(4):
        value = run(live.packed.ORIGINAL, test=witnesses, mode=mode)
        if first is None:
            first = value
        check(value == first, ("state, cache, candidate probability bits", mode))
    print("draft witnesses complete", first[1], flush=True)


def trial(_, ids, overlay, *, task, mode):
    check(overlay == live.packed.ORIGINAL, "reference row-v1")
    select = Window(mode)
    suite.verify_clients()

    def request(proc, key, pid, model):
        before = suite.load_counters(pid)
        row = row_long.measure(public.api, public.http.route, check, proc, key, pid, model, task, qk=True)
        suite.pressure(before, suite.load_counters(pid))
        return row

    def review(data, profile, row):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            ),
            "engine fault",
        )
        plans, parts = public.prefill(data, profile, 16384)
        check(
            len(plans) == 1
            and plans[0][:4] == (1, 32765, 16384, 2048)
            and [n for _, n, _, _ in parts] == [16384, 16381],
            "PP dispatch",
        )
        size = loaded(data, mode, False)
        check(b"ROWDRAFTCAP " not in data and b"ROWDRAFTNEXT " not in data, "diagnostics in timing")
        row_long.reconcile(data, row, check, reserve=0)
        pp, tg = row["prompt_ms"], row["decode_ms"]
        check(min(pp, tg) >= 1000, "short phase")
        print(
            "rate",
            task,
            mode,
            plans[0],
            row["prompt_read"] * 1000 / pp,
            row["engine_generated"] * 1000 / tg,
            flush=True,
        )
        return pp, tg, size

    result = public.drive(CAPACITY, overlay, 16384, request, review, instrument=select)
    suite.verify_clients()
    return result


def rates(run):
    metrics = {key: {m: [] for m in range(4)} for key in ("summary", "ja")}
    first = [
        (m, t)
        for i, m in enumerate((0, 1, 3, 2))
        for t in (("summary", "ja") if i % 2 == 0 else ("ja", "summary"))
    ]
    for m, t in first + first[::-1]:
        print("server", t, m, flush=True)
        metrics[t][m].append(run(live.packed.ORIGINAL, test=trial, mode=m, task=t))
    for task, rows in metrics.items():
        check(all(r[2] == rows[0][0][2] for arms in rows.values() for r in arms), "pack size")
        print("PP and TG ms and pack", task, rows, flush=True)
        for base, new in ((0, 1), (0, 2), (1, 3), (2, 3), (0, 3)):
            for phase in (0, 1):
                delta = [b[phase] - a[phase] for a, b in zip(rows[base], rows[new], strict=True)]
                print("change", task, base, new, phase, delta, all(d < 0 for d in delta), flush=True)


def main():
    stage = os.environ["STRATA_ROW_DGX_TEST"]
    check(REVISION and PRODUCTS and stage in ("compare", "rates"), "graph stage")
    print("stage", stage, flush=True)
    live.main(dict(compare=compare, rates=rates)[stage])


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("draft split graph")

    os.umask(0o077)
    with LOCK.open("r") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(13200)
        main()
        signal.alarm(0)
