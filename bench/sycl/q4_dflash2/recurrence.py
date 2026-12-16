"""Counted Unbound requests for the separately qualified prefill GDN paths."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import re
import statistics
import sys
import tempfile

from compare import process
from screen import PYTHON, digest, git, require
from sweeps import Sweep

ORDERS = ("ABC", "CBA", "BCA", "ACB", "CAB", "BAC")
PAIRS = ("BA", "CB", "CA")
MODES = {"A": 0, "B": 1, "C": 2}
TOKENS = 33185
CAP = 40960


@dataclass(frozen=True)
class Recurrence(Sweep):
    mode: int
    exact = True

    def settings(self, trace):
        require((self.context, self.minimum, self.balance) == (65536, TOKENS, 0)
                and self.mode in MODES.values(), "recurrence case")
        return {"STRATA_QWEN4_PREFILL_GDN": str(self.mode), "STRATA_QWEN4_PREFILL_FENCE": "0"}

    def inspect_native(self, env, trace):
        # For HV=32 on BMG, without these overrides the layer-major
        # dispatcher always takes the column pipeline for positive T.
        # The two explicit modes throw on unsupported dispatch.
        for name, value in self.settings(trace).items():
            require([x for x in env if x.startswith((name + "=").encode())] ==
                    [f"{name}={value}".encode()], name)
        for name in ("STRATA_GDN_", "STRATA_SYCL_GDN_PREFILL_", "STRATA_QWEN4_PREFILL_DQ4K=",
                     "STRATA_QWEN4_PREFILL_ID_CHECK=", "STRATA_KPROF=", "STRATA_STATE_HASH",
                     "STRATA_DF2_LOG_MIB="):
            require(not any(x.startswith(name.encode()) for x in env), name)
        log = [x for x in env if x.startswith(b"STRATA_DF2_RING_LOG=")]
        require(log == [b"STRATA_DF2_RING_LOG=1"], "draft history")

    def validate(self, server, rows, cap, trace):
        super().validate(server, rows, cap, trace)
        require(cap == CAP and "Intel(R) Arc(TM) B570 Graphics" in server, "hardware or cap")
        for marker in ("UR_RESULT_ERROR", "Exception caught", "device lost", "draft queue failed",
                       "the log is off", "the ring starts over", "strata dflash2 ring: request",
                       "Q4PF ", "Q4SUB ", "Q4WIN ", "Q4EX ", "Q4 prefill ids "):
            require(marker not in server, marker)
        for row in rows:
            require(row["sweep"][0] == TOKENS - 1 and row["read_tokens"] == TOKENS and
                    row["reused_tokens"] == 0 and row["prompt_tokens"] == TOKENS,
                    "counted input")
            require(re.fullmatch(r"[0-9a-f]{64}", row["request_sha256"]) is not None, "request hash")
        require(len({row["request_sha256"] for row in rows}) == len(rows), "repeated body")


def compare(groups):
    require(tuple("".join(g) for g in groups) == ORDERS, "process order")
    results = {}
    for pair in PAIRS:
        change, base = pair
        passed = []
        for pos in (0, 1):
            for key in ("prompt_ms", "ttft_s"):
                control, variant = ([group[a][pos][key] for group in groups] for a in (base, change))
                require(all(v > 0 and math.isfinite(v) for v in control + variant), key)
                wins = sum(y < x for x, y in zip(control, variant, strict=True))
                ratio = statistics.median(variant) / statistics.median(control)
                passed.append(wins >= 4 and ratio < 1)
                print("contrast", pair, pos, key, "wins", wins, "ratio", ratio, flush=True)
        results[pair] = all(passed)
    return results


def timing_verdict(gates):
    require(set(gates) == set(PAIRS) and all(type(value) is bool for value in gates.values()), "gates")
    # Exit 3 distinguishes an unfavorable contrast from a failed worker.
    # Preserve each candidate's predeclared eligibility independently.
    verdict = {"contrasts": gates, "eligible": {"B": gates["BA"], "C": gates["CB"] and gates["CA"]}}
    print("timing_verdict", json.dumps(verdict, sort_keys=True), flush=True)
    return 0 if all(gates.values()) else 3


@dataclass(frozen=True)
class RowTrial(Recurrence):
    grouping: int

    def settings(self, trace):
        require(not trace and self.grouping in range(3) and self.mode == 0, "row trial")
        return {**super().settings(trace), "STRATA_QWEN4_PREFILL_ROWS": str(self.grouping)}

    def validate(self, server, rows, cap, trace):
        super().validate(server, rows, cap, trace)
        markers = [s for s in server.splitlines() if s.startswith("Q4 prefill rows ")]
        expected = [f"Q4 prefill rows mode={self.grouping} selected={self.grouping} layer=0 "
                    f"rows={(TOKENS-1)*8} audited=0"] * len(rows) if self.grouping else []
        require(markers == expected, ("prefill row dispatch", markers))


def time_rows(rev, balanced=False):
    from screen import STATE, admit
    admit(STATE)
    hashes = ("d2bff7c04a557797dbe00c71e3316e5c510b00abd8cd02c3e55e875efeee6531",
              "e1c934439de3c9c144612f7fb4296615789b6ce6952986f6fad6445b2e8f8911")
    root = Path(tempfile.mkdtemp(prefix="strata-q4-row-speed-"))
    print(root, rev, flush=True)
    samples = []
    order = ORDERS if balanced else ORDERS[:2]
    for i, arm in enumerate(MODES[k] for group in order for k in group):
        label = f"{i}-{arm}"
        rows = process(root, rev, label, "Q", "prefill", CAP, False,
                       sweep=RowTrial(65536, TOKENS, 0, 0, arm))
        for row, expected in zip(rows, hashes, strict=True):
            require(row["request_sha256"] == expected and row["generated_tokens"] == 24 and
                    row["sweep"] == (33184, 967, 2054356992), "workload or placement")
            print("row-time", label, expected[:12], row["prompt_ms"], row["prompt_tps"],
                  row["ttft_s"], row.get("output_sha256"), row.get("reasoning_sha256"), flush=True)
        samples.append(rows)
    admit(STATE)
    if balanced:
        groups = [dict(zip(seq, samples[i*3:i*3+3], strict=True)) for i, seq in enumerate(order)]
        raise SystemExit(timing_verdict(compare(groups)))
    for a, b in ((0, 1), (1, 2), (0, 2)):
        for pos in (0, 1):
            wins = all(samples[k(b)][pos]["prompt_ms"] < samples[k(a)][pos]["prompt_ms"]
                       for k in (lambda x: x, lambda x: 5-x))
            def ttft(x):
                return samples[x][pos]["ttft_s"] + samples[5-x][pos]["ttft_s"]
            print("row-gate", a, b, pos, wins, ttft(b) <= ttft(a), flush=True)


def main():
    args = sys.argv[1:]
    if args in (["rows"], ["rows-balanced"]):
        require(digest(Path(sys.executable)) == PYTHON, "Python")
        return time_rows(git("rev-parse", "HEAD"), args == ["rows-balanced"])
    audit = args == ["audit"]
    require(audit or (len(args) == 2 and args[0] == "timing" and
                      re.fullmatch("[0-9a-f]{64}", args[1])), "audit or timing with audit hash")
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    rev = git("rev-parse", "HEAD")
    if not audit:
        proof = "Verified first counted GDN request " + args[1]
        require(git("show", rev + ":docs/QWEN4_ARC.md").splitlines().count(proof) == 1, "audit record")
    root = Path(tempfile.mkdtemp(prefix=f"strata-q4-recurrence-{args[0]}-"))
    print(root, flush=True)
    samples, groups = {}, []
    for i, order in enumerate(ORDERS[:1] if audit else ORDERS):
        group = {}
        for arm in order:
            label = f"{i}-{arm}"
            sweep = Recurrence(65536, TOKENS, 0, MODES[arm])
            rows = process(root, rev, label, "Q", "prefill", CAP, audit, sweep=sweep)
            require(len(rows) == (1 if audit else 2), "request count")
            for pos, row in enumerate(rows):
                entry = row["request_sha256"], row["read_tokens"], row["sweep"]
                require(samples.setdefault(pos, entry) == entry, "request, length or placement changed")
                if not audit and pos == 0:
                    require(entry[0] == args[1], "counted input differs from audit")
                print(label, pos, *entry, row["prompt_ms"], row["prompt_tps"], row["ttft_s"], flush=True)
            group[arm] = rows
        groups.append(group)
    if audit:
        print("audit passed", samples[0])
    else:
        gates = compare(groups)
        raise SystemExit(timing_verdict(gates))


if __name__ == "__main__":
    main()
