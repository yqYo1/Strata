"""Repeat the fastest PP combination against the unmodified QSA input and layout."""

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

import bytes_proof as proof
import pp_link


# Two Gray cycles in reverse worker order. All selection lives
# in this diagnostic controller. No task identity reaches inference.
ORDER = (0, 1, 3, 2, 6, 7, 5, 4)


class Stage:
    protocol = proof
    option = "STRATA_ROW_PP_E2M1"
    levels = ORDER
    audit = False
    pp_lengths = (16384, 16381)

    def __init__(self, mask):
        check(mask in self.levels, "PP mask")
        self.mask = mask

    def verify(self):
        self.protocol.guard()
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
        args[0] = self.protocol.work() / "strata"
        check(
            not any(
                k in child
                for k in (
                    "STRATA_DECODE_TIMING",
                    "STRATA_ROW_PP_E2M1_CHECK",
                    "STRATA_ROW_EDGE",
                    "STRATA_ROW_SLAB",
                    "STRATA_STATE_HASH_GDN",
                    "STRATA_STATE_HASH",
                    "STRATA_QWEN4_DECODE_WINDOWS",
                    "STRATA_ROW_CHECK_SLOTS",
                    "STRATA_DF2_TIMING",
                    "UR_ENABLE_LAYERS",
                )
            ),
            "timing baseline",
        )
        check(self.option + "_CHECK" not in child and self.option not in child, "PP override")
        child[self.option] = str(self.mask)
        if self.audit:
            child[self.option + "_CHECK"] = "1"
        self.log = Path(child["HOME"]) / "worker.log"

    def evidence(self, data):
        proof.coverage(data, self.mask, int(self.audit), (16384, 16381), steps=self.protocol is not proof)

    @staticmethod
    def report_error(error, key):
        # Retain the server reason without echoing headers or text deltas.
        fields = {
            name: str(error[name]).replace(key, "<key>")[:1024]
            for name in ("type", "code", "message")
            if isinstance(error, dict) and name in error
        }
        print("native SSE error", fields or type(error).__name__, flush=True)

    def failed_request(self, key):
        # The normal review waits for all turns. Preserve dispatch on a
        # client-side stop too, without observing any extra device state.
        if not self.log.is_file() or self.log.stat().st_size > 32 << 20:
            print("no bounded worker evidence", flush=True)
            return
        data = self.log.read_bytes().replace(key.encode(), b"<key>")
        for tag in (
            b"Q4 prefill ",
            b"Q4QSA ",
            b"ROWOWNERS ",
            b"ROWPPARENA ",
            b"ROWBYTES ",
            b"ROWSLABINVALID ",
            b"ROWSWEEP ",
            b"ROWUPLOAD ",
            b"ROWAUTO ",
            b"STRATA fatal",
            b"ROWPROCESS ",
            b"strata serve: prompt ",
        ):
            lines = [l[:210] for l in data.splitlines() if l.startswith(tag)]
            print("failure", tag, len(lines), lines[-2:], flush=True)
        for line in data.splitlines()[-48:]:
            if re.search(
                rb"error|failed|fatal|abort|exception|fault|invalid|terminate|what\(\)|watchdog|"
                rb"assertion|mismatch|ze_result|device lost|overflow|not finite|nonfinite|row input",
                line,
                re.I,
            ):
                print("native error", line[:400], flush=True)
        self.evidence(data)


class Blocks:
    def __init__(self):
        self.witness = {}
        self.count = 0

    def __call__(self, task, name, n, words):
        check(n and len(words) == (n + 15) // 16, "non-empty client blocks")
        base_n, base = self.witness.setdefault((task, name), (n, words))
        first = next((i for i, (a, b) in enumerate(zip(base, words)) if a != b), min(len(base), len(words)))
        same = base_n == n and first == len(base) == len(words)
        self.count += 1
        print("client comparison", task, name, n, base_n, "same" if same else first * 16, flush=True)
        # Keep the ordinary whole-text and independent draft guards in measure().


def service(data, rows, task, mode, *, audit=False):
    clocks = re.findall(rb"^ROWPROCESS .+$", data, re.M)
    sections = [
        re.findall(pattern, data, re.M)
        for pattern in (rb"^ROWLIMIT .+$", rb"^ROWGEN .+$", rb"^strata serve: prompt .+$")
    ]
    check(all(len(g) == len(rows) for g in sections) and len(clocks) == 5 * len(rows), "accounting")
    for i, r in enumerate(rows):
        frames = [*(g[i] for g in sections), *clocks[5 * i : 5 * i + 5]]
        row_long.reconcile(b"\n".join(frames) + b"\n", r, check, reserve=0)
        check(
            r["reused"] == (32765 if i else 0)
            and r["prompt_read"] + r["reused"] == 32769
            and r["engine_generated"] - r["output_tokens"] in (0, 1)
            and r["drafts_offered"] >= r["drafts_accepted"] > 0,
            "cache or counters",
        )
        print(
            "audit_rates" if audit else "rates",
            task,
            mode,
            i,
            r["prompt_read"],
            r["reused"],
            r["prompt_ms"],
            r["engine_generated"],
            r["decode_ms"],
            r["drafts_accepted"],
            r["drafts_offered"],
            flush=True,
        )


def trial(_, ids, overlay, *, mode, task, seen, blocks, stage=Stage):
    check(overlay == public.live.packed.ORIGINAL, "row-v1")
    policy = stage(mode)

    def request(proc, key, pid, model):
        rows = []
        for turn in range(2):
            time.sleep(2.2)
            begin = suite.load_counters(pid)
            try:
                r = row_long.measure(
                    public.api,
                    public.http.route,
                    check,
                    proc,
                    key,
                    pid,
                    model,
                    task,
                    qk=True,
                    blocks=blocks,
                    on_error=lambda e: policy.report_error(e, key),
                    fingerprints=seen,
                    model_id=(task, turn),
                    prior=[x["id"] for x in rows],
                )
            except Exception:
                # Pressure through the client stop, before reading the worker log.
                try:
                    suite.pressure(begin, suite.load_counters(pid))
                except Exception as err:
                    print("pressure unavailable", type(err).__name__, flush=True)
                try:
                    policy.failed_request(key)
                except Exception as err:
                    print("incomplete failure observation", type(err).__name__, flush=True)
                raise
            suite.pressure(begin, suite.load_counters(pid))
            rows.append(r)
        return rows

    def review(data, profile, rows):
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR ",
                data,
                re.I | re.M,
            )
            and not re.search(
                rb"^(?:Q4 routes |strata decode timing:|ROWBYTEDIFF |ROWVEDGE |ROWCAPTURE |"
                rb"ROWEDGE |ROWSLAB|ROWPRODUCT |ROWTOKENS |strata prefill: GDN_HASH )",
                data,
                re.M,
            ),
            "service status",
        )
        lengths = policy.pp_lengths
        plans, sweeps = public.prefill(data, profile, lengths[0])
        check(
            len(plans) == len(rows)
            and plans[0][:4] == (1, 32765, lengths[0], 2048)
            and plans[1] == (0,) * 7
            and tuple(n for _, n, _, _ in sweeps) == lengths,
            "unchanged PP",
        )
        policy.evidence(data)
        service(data, rows, task, mode, audit=policy.audit)

    public.drive(pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)


def main():
    Stage(0).verify()
    # Adjacent process pairs, with each text tried in both orders twice.
    seq = [(task, m) for task in ("summary", "ja", "ja", "summary") for m in (0, 7, 7, 0)]
    check(len(seq) == 16 and len(set(seq)) == 4, "paired workers")

    def compare(run):
        seen = {}
        blocks = Blocks()
        for j, (task, m) in enumerate(seq, 1):
            check(signal.getitimer(signal.ITIMER_REAL)[0] > 1200, "incomplete order")
            print("factor", j, task, m, flush=True)
            started = time.monotonic()
            run(public.live.packed.ORIGINAL, test=trial, task=task, mode=m, seen=seen, blocks=blocks)
            print("complete", j, task, m, time.monotonic() - started, flush=True)
        check(len(seen) == 4 and len(blocks.witness) == 4 and blocks.count == 64, "service evidence")

    public.live.main(compare)
    Stage(0).verify()
    print("PP service series complete", flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("PP combined pair")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(12600)
        main()
        signal.alarm(0)
