"""Isolate startup, first graph use and replay from the PP value layout."""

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

import value_proof as proof
import pp_link


class Handoff:
    def __init__(self, arm, early, trace):
        self.early = early
        self.trace = trace
        self.launch = None
        check(arm in (0, 1) and early in (0, 1), "PP selection")
        self.arm = arm

    def verify(self):
        proof.guard()
        suite.verify_clients()
        path = Path(__file__).resolve()
        check(
            path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
            "timing controller",
        )

    def configure(self, args, child):
        self.verify()
        check(
            args[0] == pp_link.CAPACITY / "strata"
            and {k: v for k, v in child.items() if k.startswith("STRATA_ROW_PP_")}
            == {"STRATA_ROW_PP_ARENA": "1", "STRATA_ROW_PP_BRIDGE": "1", "STRATA_ROW_PP_BCS": "2"}
            and child["STRATA_QWEN4_LM_MAX_W"] == "16384"
            and child["STRATA_ROW_POOL"] == "4"
            and child["STRATA_SH_STREAM"] == "0"
            and child["STRATA_QWEN4_PREFILL_QSA"] == "5"
            and not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay"))
            and args[args.index("--pcie-frac") + 1] == "0"
            and args[args.index("--adapt-async") + 1] == "0",
            "unchanged service",
        )
        args[0] = proof.work() / "strata"
        child["STRATA_ROW_PP_VALUE"] = str(self.arm)
        child["STRATA_ROW_CAPTURE_START"] = str(self.early)
        check("STRATA_DECODE_TIMING" not in child, "timing baseline")
        if self.trace:
            child["STRATA_DECODE_TIMING"] = "1"
        self.launch = time.monotonic_ns()


def graphs(data, rows, early):
    start, tg_ns = proof.capture_report(data, early, 3)
    frames = re.findall(rb"^strata decode timing: (.*)$", data, re.M)
    check(len(frames) == 2, "two decode summaries")
    for i, frame in enumerate(frames):
        fields = re.findall(rb"\d+(?:\.\d+)?", frame)
        check(len(fields) == 18, ("decode summary", frame))
        w = int(fields[0])
        (
            avg,
            accepted,
            wall,
            verify,
            wait,
            pool,
            plan,
            actq,
            jobs,
            run,
            stage,
            commit,
            draft,
            misses,
            entries,
            hits,
            pcie,
        ) = map(float, fields[1:])
        row = rows[i]
        n = row["engine_generated"]
        check(
            w - (n - row["drafts_accepted"]) in (0, 1)
            and abs(n / w - accepted) <= 0.0051
            and abs(1 + row["drafts_offered"] / w - avg) <= 0.0051
            and abs(wall - row["decode_ms"] / w) <= 0.0051 + 1.1 / w
            and misses > 0
            and entries >= misses
            and hits > 0
            and pcie == 0,
            ("decode activity", frame),
        )
        residual = row["decode_ms"] / w - verify - commit - draft
        # PLE can run inside a service interval. Do not add the stage figure again.
        inner = verify - wait - pool
        check(
            min(residual, inner) >= -0.021 - 1.1 / w and (inner + 0.021) * w * 1e6 >= (0 if i else tg_ns),
            ("clock coverage", frame, inner, residual),
        )
        print(
            "phase",
            i,
            frame.decode(),
            "capture",
            tg_ns if not i else 0,
            "other_verify",
            inner,
            "outer",
            residual,
            flush=True,
        )
    return start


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


def trial(_, ids, overlay, *, task, arm, early, observed):
    check(overlay == public.live.packed.ORIGINAL, "original layout")
    select = Handoff(arm, early, True)

    def request(proc, key, pid, model):
        print("to_admission", time.monotonic_ns() - select.launch, flush=True)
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
        plans, sweeps = public.prefill(data, profile, 16384)
        print("handoff", task, arm, plans, flush=True)
        check(
            len(plans) == 2 and plans[0][:4] == (1, 32765, 16384, 2048) and plans[1] == (0,) * 7, "PP loan"
        )
        check([n for _, n, _, _ in sweeps] == [16384, 16381], "PP windows")
        proof.coverage(data, arm, (16384, 16381))
        for index, r in enumerate(rows):
            print(
                "rates",
                task,
                arm,
                index,
                r["prompt_read"],
                r["reused"],
                r["prompt_ms"],
                r["engine_generated"],
                r["decode_ms"],
                r["drafts_accepted"],
                r["drafts_offered"],
                flush=True,
            )
        observations(data, rows)
        graphs(data, rows, early)
        return [(r["prompt_ms"], r["decode_ms"]) for r in rows]

    # Revalidate both before and after this handoff. drive checks its
    # controller and instrument again right at worker ownership changes.
    result = public.drive(pp_link.CAPACITY, overlay, 16384, request, review, instrument=select)
    return result


def main():
    observed = {}

    def compare(run):
        task = os.environ["STRATA_ROW_VALUE_TASK"]
        check(task in ("ja", "summary"), "workload")
        outcomes = {i: [] for i in range(4)}
        for digit in "01322310":
            arm = int(digit) % 2
            early = int(digit) // 2
            print("policy", task, digit, flush=True)
            print("replay", task, arm, flush=True)
            metrics = run(
                public.live.packed.ORIGINAL, test=trial, task=task, arm=arm, early=early, observed=observed
            )
            outcomes[int(digit)].append(metrics)
        for before, after in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3)):
            for turn in (0, 1):
                for col, phase in enumerate(("PP", "TG")):
                    diff = [
                        test[turn][col] - ref[turn][col]
                        for ref, test in zip(outcomes[before], outcomes[after], strict=True)
                    ]
                    print("delta_ms", task, before, after, turn, phase, diff, flush=True)

    public.live.main(compare)


if __name__ == "__main__":

    def expired(*_):
        raise TimeoutError("PP value replay")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(10000)
        main()
        signal.alarm(0)
