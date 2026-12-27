"""Measure how much of a serial PP difference survives a same-prompt retry."""

import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_suite as suite
from dual_suite import public, row_long
from run import LOCK, ROOT, check, git

import wide_trial as wide

BASE = "7c36024264c2064e0ea1ae6ab8d44f2e289e649d"
ARMS = {"A": (0, 0), "B": (2, 0), "C": (2, 1)}


class Handoff(wide.Window):
    def __init__(self, arm):
        self.arm = arm
        mode, self.pin = ARMS[arm]
        super().__init__(mode)

    def configure(self, args, child):
        super().configure(args, child)
        child["STRATA_ROW_PP_PIN"] = str(self.pin)

    def verify(self):
        super().verify()
        path = Path(__file__).resolve()
        check(
            path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
            "replay script",
        )
        git(ROOT, "merge-base", "--is-ancestor", BASE, sys.argv[1])
        for mod in (wide, suite, public):
            path = Path(mod.__file__).resolve()
            check(
                path.read_bytes() == git(ROOT, "show", BASE + ":" + str(path.relative_to(ROOT))),
                "wide HTTP reference",
            )
        suite.verify_clients()


def observations(data, rows):
    native = re.findall(rb"^strata serve: prompt .+$", data, re.M)
    clocks = re.findall(rb"^ROWPROCESS .+$", data, re.M)
    limits = re.findall(rb"^ROWLIMIT .+$", data, re.M)
    gens = re.findall(rb"^ROWGEN .+$", data, re.M)
    check(
        len(native) == len(limits) == len(gens) == len(rows) == 2 and len(clocks) == 10,
        "two complete passes",
    )
    for i, row in enumerate(rows):
        frames = [limits[i], gens[i], native[i], *clocks[5 * i : 5 * i + 5]]
        row_long.reconcile(b"\n".join(frames) + b"\n", row, check, reserve=0)
        _, _, wall, user, system, voluntary, preemptions = clocks[5 * i + 3].split()
        excess = row["engine_generated"] - row["output_tokens"]
        check(wall != b"0" and excess in (0, 1), "worker accounting")
        print(
            "exposure",
            i,
            int(wall),
            int(user) + int(system),
            int(voluntary),
            int(preemptions),
            row["prompt_read"],
            row["engine_generated"],
            "excess",
            excess,
            flush=True,
        )


def trial(_, ids, overlay, *, task, arm, observed):
    check(overlay == public.live.packed.ORIGINAL, "original layout")
    select = Handoff(arm)

    def request(proc, key, pid, model):
        history = []
        rows = []
        for turn in (0, 1):
            time.sleep(2.2)
            print("pass", task, arm, turn, flush=True)
            start = suite.load_counters(pid)
            row = row_long.measure(
                public.api,
                public.http.route,
                check,
                proc,
                key,
                pid,
                model,
                task,
                qk=True,
                fingerprints=observed,
                model_id=(overlay.name, turn),
                prior=history,
            )
            suite.pressure(start, suite.load_counters(pid))
            check(
                row["reused"] == observed.setdefault(("reuse", task, turn), row["reused"]),
                "unstable cache boundary",
            )
            check(
                row["prompt_ms"] > 0
                and row["decode_ms"] >= 1000
                and row["drafts_offered"] >= row["drafts_accepted"] > 0,
                "short phase or no draft",
            )
            history.append(row["id"])
            rows.append(row)
        return rows

    def review(data, profile, rows):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            ),
            "engine fault",
        )
        plans, sweeps = public.prefill(data, profile, 32768)
        print("handoff", task, arm, plans, flush=True)
        mode = select.mode
        check(
            len(plans) == 2
            and plans[0][:4] == (1, 32765, 32765 if mode else 16384, 2048)
            and plans[1] == (0,) * 7,
            "only the first request uses PP loan",
        )
        check([n for _, n, _, _ in sweeps] == ([32765] if mode else [16384, 16381]), "PP coverage")
        check(
            re.findall(rb"^ROWWIDE (.*)$", data, re.M) == ([b"32765 1 32765 2048"] if mode else []),
            "fitted window dispatch",
        )
        wide.mid.witness(data, mode)
        if mode:
            wide.moved(data, select.pin)
        else:
            check(b"ROWPIN " not in data and b"ROWTRANSFER " not in data, "reference copy")
        observations(data, rows)
        return [(r["prompt_ms"], r["decode_ms"]) for r in rows]

    # Revalidate both before and after this handoff. drive checks its
    # controller and instrument again right at worker ownership changes.
    result = public.drive(wide.CAPACITY, overlay, 32768, request, review, instrument=select)
    return result


def main():
    observed = {}

    def compare(run):
        for task in ("ja", "summary"):
            outcomes = {k: [] for k in ARMS}
            for arm in "ABCCBA":
                print("replay", task, arm, flush=True)
                metrics = run(
                    public.live.packed.ORIGINAL, test=trial, task=task, arm=arm, observed=observed
                )
                outcomes[arm].append(metrics)
            for base, candidate in ("AB", "BC", "AC"):
                for turn in (0, 1):
                    for col, phase in enumerate(("PP", "TG")):
                        diff = [
                            test[turn][col] - ref[turn][col]
                            for ref, test in zip(outcomes[base], outcomes[candidate], strict=True)
                        ]
                        print("delta_ms", task, base, candidate, turn, phase, diff, flush=True)

    public.live.main(compare)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("wide phase replay")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(10000)
        main()
        signal.alarm(0)
