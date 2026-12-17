"""Matched long-generation and multi-turn screens for the G8 prefill recurrence."""
import json
from pathlib import Path
import re
import statistics
import sys
import tempfile

from compare import CODE, process
from recurrence import CAP, MODES, Recurrence, TOKENS
from screen import PYTHON, STATE, admit, digest, git, require

ORDER = ("AC", "CA", "CA", "AC")
FIELDS = ("request_sha256", "read_tokens", "reused_tokens", "generated_tokens",
          "drafts_accepted", "drafts_offered", "prompt_ms", "prompt_tps", "ttft_s",
          "decode_ms", "decode_tps", "total_s", "output_sha256", "reasoning_sha256")


def check_routes(server, rows, case):
    for bad in ("UR_RESULT_ERROR", "device lost", "draft queue failed", "the log is off",
                "asynchronous exception", "KV streaming:", "strata trace:", "Q4PF ", "Q4SUB "):
        require(bad not in server, bad)
    for marker in ("PLE table locked in RAM", "selector codebooks: Q4_0 rows", "DFlash2 drafter on"):
        require(marker in server, marker)
    plans = re.findall(r"Q4 prefill calls=(\d+) begin=(\d+) count=(\d+) route=(\w+) width=(\d+) "
                       r"chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)", server)
    require(len(plans) >= len(rows), ("plans", plans))
    print("routes", plans, flush=True)
    if case != "agent":
        n = rows[0]["read_tokens"]-1
        plan, = [x for x in plans if x[2]==str(n)]
        require(plan[:6]==("1","0",str(n),"layer",str(n),"2048") and
                0<int(plan[6])==int(plan[8])<2244 and int(plan[7])>=45136*n, "long route")
        return plan
    return None


def describe(rows):
    for row in rows:
        print("sample", json.dumps({k:row.get(k) for k in FIELDS}), flush=True)
    wall = (rows[-1]["client_interval"]["request_end_monotonic_ns"]-
            rows[0]["client_interval"]["request_begin_monotonic_ns"])/1e9
    tg = 1000*sum(r["generated_tokens"] for r in rows)/sum(r["decode_ms"] for r in rows)
    accept = sum(r["drafts_accepted"] for r in rows)/sum(r["drafts_offered"] for r in rows)
    item = {"tg":tg, "wall":wall, "accept":accept,
            "prompt":sum(r["prompt_ms"] for r in rows), "ttft":sum(r["ttft_s"] for r in rows)}
    print("summary", json.dumps(item), flush=True)
    return item


def main():
    rev = git("rev-parse", "HEAD")
    require(len(sys.argv)==3 and sys.argv[1]==rev and digest(Path(sys.executable))==PYTHON, "inputs")
    case = sys.argv[2]
    require(case in ("agent","code","prose"), "case")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-g8-"+case+"-"))
    print("owned", rev, root, flush=True)
    groups = []
    reference = None
    for i,order in enumerate(ORDER):
        group = {}
        for arm in order:
            label = f"{i}-{arm}"
            rec = Recurrence(65536, TOKENS, 0, MODES[arm])
            rows = process(root, rev, label, "Q", case, CAP, recurrence=rec)
            group[arm] = describe(rows)
            plan = check_routes((root/label/"server.log").read_text(errors="replace"),rows,case)
            key = (rows[0]["request_sha256"],plan)
            if reference is None:
                reference = key
            require(key==reference, "changed opening or long placement")
            if case=="code":
                require(rows[0]["output_sha256"]==CODE and group[arm]["accept"]>=0.60, "code answer or drafts")
        groups.append(group)
    admit(STATE)
    for metric in ("tg","wall","prompt","ttft"):
        a,c = ([g[arm][metric] for g in groups] for arm in "AC")
        print("contrast", metric, statistics.mean(a), statistics.mean(c),
              sum((y>=x if metric=="tg" else y<=x) for x,y in zip(a,c,strict=True)),flush=True)
    print("closed suite", case, flush=True)


# Latin square with reverse pairs. Keep the two generation workloads separate.
QSA_ORDERS = ("ABDC", "CDBA", "BCAD", "DACB")
QSA_PAIRS = ("AB", "AC", "AD", "BD", "CD")


def qsa_design(exact):
    arms = "ABEI" if exact else "ABCD"
    table = str.maketrans("ABCD", arms)
    return (arms, tuple(o.translate(table) for o in QSA_ORDERS),
            tuple(p.translate(table) for p in QSA_PAIRS))


def qsa_decisions(groups, exact=False):
    arms, _, pairs = qsa_design(exact)
    require(len(groups) == 4 and all(set(g) == set(arms) for g in groups), "coverage")
    decisions = {}
    for pair in pairs:
        outcome = {}
        for metric in ("prompt", "ttft", "tg", "wall"):
            a, b = ([g[k][metric] for g in groups] for k in pair)
            ratio = statistics.median(b) / statistics.median(a)
            wins = sum((y >= x if metric == "tg" else y < x) for x, y in zip(a, b, strict=True))
            outcome[metric] = (ratio, wins)
        decisions[pair] = outcome
    return decisions


def qsa_generation(case, rev, exact=False, *, narrow=False):
    from qsa import ARMS
    _, orders, _ = qsa_design(exact)
    if narrow:
        require(case == "code" and exact, "narrow scope")
        orders = ("AE", "EA")
    continuation = None
    require(case in ("code", "prose") and git("rev-parse", "@{u}") == rev, "generation scope")
    admit(STATE)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-qsa-" + case + "-"))
    print(root, flush=True)
    groups = []
    reference = None
    for i, order in enumerate(orders):
        group = {}
        for arm in order:
            label = f"{i}-{arm}"
            rows = process(root, rev, label, "Q", case, CAP, service_mask=ARMS[arm])
            row, = rows
            group[arm] = describe(rows)
            server = (root / label / "server.log").read_text(errors="replace")
            require("Q4Stage " not in server and "Q4QSA " not in server, "audit on clean generation")
            plan = check_routes(server, rows, case)
            key = row["request_sha256"], plan
            if reference is None:
                reference = key
            require(key == reference and row["output_sha256"] and row["reasoning_sha256"],
                    "request, placement or output evidence")
            if narrow:
                require(row["request_sha256"] == "89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32"
                        and row["reasoning_sha256"] == "7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff"
                        and (row["read_tokens"], row["reused_tokens"], row["generated_tokens"],
                             row["drafts_accepted"], row["drafts_offered"]) == (33184, 0, 1949, 1680, 1737),
                        "narrow baseline drift")
            if exact:
                observed = tuple(row[k] for k in ("reasoning_sha256", "output_sha256", "generated_tokens",
                                                  "drafts_accepted", "drafts_offered"))
                if continuation is None:
                    continuation = observed
                require(observed == continuation, "changed exact continuation or draft work")
            if case == "code":
                require(row["output_sha256"] == CODE and group[arm]["accept"] >= .60, "code or acceptance")
        groups.append(group)
    admit(STATE)
    if narrow:
        for metric in ("prompt", "ttft", "tg", "wall"):
            a, e = ([g[k][metric] for g in groups] for k in "AE")
            print("narrow", metric, a, e, statistics.mean(e)/statistics.mean(a), flush=True)
        return
    for pair, result in qsa_decisions(groups, exact).items():
        print("generation comparison", pair, result, flush=True)


if __name__ == "__main__":
    main()
