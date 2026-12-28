"""Full cold summary prefixes on renewed conversations in one process, with PP GDN checks."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_time as timing
from bytes_time import check, git, ROOT, LOCK, proof, public, row_long

STATE = b"ba19 f924 b4bf c7b9 f4a1 6aad 23b1 5cca 352f 0f31 920e e956 2414 eb85 3504 fdef ff46 9f45 7214 ba80 6b14 ed39 d7c3 7045 6351 e8f1 6c04 efc1 9c7e 4771".split()
EXPECTED = (
    2075,
    60,
    "f615515d62155dceefcb2eee95d93155c243ddd42e209ef2d000bb28f5711b68",
    "52a9dcff5fae98d102b8d47afc7a10f2d3f36bf816caccff77f7291718e8aa1b",
)
ORDER = (0, 2, 2, 0)
RUNS = 12


class Policy(timing.Stage):
    def verify(self):
        super().verify()
        path = Path(__file__).resolve()
        check(
            path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
            "state repeat driver",
        )

    def configure(self, args, child):
        super().configure(args, child)
        check(
            not {
                "STRATA_ROW_ROUTE_FILE",
                "STRATA_LAYER_HASH_FILE",
                "STRATA_STATE_HASH_GDN",
                "STRATA_ROW_CHECK_LOGITS_FD",
                "STRATA_TRACE",
                "STRATA_DOORBELL_CHECK",
            }.intersection(child),
            "extra instrumentation",
        )
        child["STRATA_STATE_HASH_GDN"] = "1"
        check("STRATA_ROW_EDGE" not in child and self.tap in (1, 2), "observer")
        child["STRATA_ROW_EDGE"] = str(self.tap)
        check("STRATA_ROW_SLAB" not in child and self.mask == 0, "slab mode")
        check(self.transfer in ORDER and "STRATA_ROW_UPLOAD" not in child, "one transfer policy")
        child["STRATA_ROW_PP_BCS"] = str(self.transfer)


def frames(data):
    result = re.findall(rb"^strata prefill: GDN_HASH (.+)$", data, re.M)
    rows = [k.split() for k in result]
    check(
        len(result) == data.count(b"GDN_HASH ")
        and all(len(r) == 30 and all(re.fullmatch(rb"[0-9a-f]{4}", x) for x in r) for r in rows),
        "PP state shape",
    )
    return rows


def boundary(row):
    changed = [i + i // 3 for i, (a, b) in enumerate(zip(STATE, row, strict=True)) if a != b]
    return changed


HC0 = b"r0 lo0 up0 inj0 h0 bf0".split()
HC1 = b"bo r1 lo1 up1 inj1 h1 bf1 router ids weights shared".split()
MARK = re.compile(rb"^ROWEDGE ([a-z0-9]+) (\d+) (\d+) (\d+) ([0-9a-f]{16})(?: ([0-9a-f]{16}))?$", re.M)


def structure(tap):
    expected = []
    for base, span in ((0, 16384), (16384, 16381)):
        chunks = [(base + i, min(span - i, 2048)) for i in range(0, span, 2048)]
        for layer in range(40):
            expected.extend((b"host", layer, p, n) for p, n in chunks)
    if tap == 2:
        for base, span in ((0, 16384), (16384, 16381)):
            chunks = [(base + i, min(span - i, 2048)) for i in range(0, span, 2048)]
            for layer in range(40):
                middle = [b"query", b"attn"] if layer % 4 == 3 else [b"conv", b"state"]
                for p, n in chunks:
                    expected.extend((s, layer, p, n) for s in HC0 + middle + HC1)
                expected.extend((b"moe", layer, p, n) for p, n in chunks)
    return expected


def observe(data, tap, reference, turn):
    expected = structure(tap)
    fields = MARK.findall(data)
    check(
        len(fields) == data.count(b"ROWEDGE ") == len(expected), ("marks", tap, len(fields), len(expected))
    )
    seen = {}
    for want, (tag, l, p, n, v, w) in zip(expected, fields, strict=True):
        key = (tag, int(l), int(p), int(n))
        check(key == want and key not in seen and (tag == b"host") == bool(w), ("shape", key, want))
        seen[key] = (v, w)
    bad = []
    if tap == 2:
        for _, l, p, n in expected[:640]:
            rec = seen[b"host", l, p, n]
            dev = tuple(seen[tag, l, p, n][0] for tag in (b"ids", b"weights"))
            if rec != dev:
                bad.append((l, p, n, rec, dev))
    a = hashlib.sha256()
    for tag, l, p, n in expected[:640]:
        a.update(b"".join(seen[tag, l, p, n]))
    print("mark check", tap, turn, len(seen), a.hexdigest(), len(bad), bad[:1], flush=True)
    if not reference:
        reference.update(seen)
    changed = [k for k in expected if reference[k] != seen[k]]
    if changed:
        for host in (True, False):
            diff = [k for k in changed if (k[0] == b"host") == host]
            if not diff:
                continue
            key = diff[0]
            print(
                "different",
                "host" if host else "device",
                len(diff),
                key,
                reference[key],
                seen[key],
                flush=True,
            )
            print("first marks", diff[:10], "last", diff[-1], flush=True)
            print(
                "by mark",
                {t: sum(k[0] == t for k in diff) for t in sorted(set(k[0] for k in diff))},
                flush=True,
            )
            print(
                "by layer",
                [
                    (l, len(z), min(z), max(z))
                    for l in sorted(set(k[1] for k in diff))
                    if (z := [k[2] for k in diff if k[1] == l])
                ],
                flush=True,
            )
    return (
        not (bad or changed)
        and a.hexdigest() == "aa6bd4abf70419ad7dd2c24e07208c7ad238aef2ec4ebee07ff7dc8e46318b78"
    )


def verify_placement(data, profile, width, transfer):
    # Same profile and transfer checks as dual_http.prefill, covering
    # all three native upload counters from this immutable worker.
    live = public.live
    # The worker publishes a physical loan on relayout and one sweep per macro window.
    # Repeated conversation turns can have different owners, even on the same loan.
    records = lambda pattern: live.numbers(data, pattern)
    limits = records(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    plans = records(
        rb"^Q4 prefill calls=(\d+) begin=-?\d+ count=(\d+) route=\w+ "
        rb"width=(\d+) chunk=(\d+) slots=(\d+) capacity=(\d+) refilled=(\d+)$"
    )
    bridge = records(rb"^ROWBRIDGE (\d+) (\d+)$")
    spans = records(rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    traffic = records(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    qsa = records(rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
    print(
        "PP routes",
        len(plans),
        len(limits),
        len(traffic),
        sum(t[0] for t in traffic),
        "attention rows",
        sum(q[1] for q in qsa),
        flush=True,
    )
    check(
        len(plans) == len(re.findall(rb"^strata serve: prompt [0-9]+ tokens ", data, re.M)) > 0,
        "plan count",
    )
    check(
        len(traffic) == len(bridge) == len(spans) == len(qsa)
        and bool(traffic) == bool(limits) == any(p[0] for p in plans),
        "PP coverage",
    )
    expected = [(transfer, 40, s) if transfer else (0, 0, 0) for s, _ in traffic]
    check(
        transfer in ORDER
        and data.count(b"ROWUPLOAD ") == len(expected)
        and records(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$") == expected
        and records(rb"^ROWPLANES (\d+) (\d+)$") == [(7, n * 320) for _, n, _, _ in qsa],
        "BCS and MoE",
    )
    check(sum(n for _, n, _, _ in qsa) == sum(p[1] for p in plans), "QSA read count")
    for calls, count, w, chunk, lent, capacity, returned in plans:
        if not calls:
            check(count == lent == capacity == returned == 0, "unexpected workspace")
        else:
            check(
                count > 0
                and 0 < w <= width
                and chunk == 2048
                and 0 < returned <= lent
                and (calls > 1 or returned == lent)
                and capacity > 0,
                "PP workspace",
            )
    for (on, runs, peak), (eligible, extra), (sent, kept), (mask, n, sel, attn) in zip(
        spans, bridge, traffic, qsa
    ):
        check(
            eligible == on == 1
            and 0 < peak <= 19
            and peak <= runs <= 40 * peak
            and extra <= sent
            and sent + kept == profile.total,
            "PP transfer balance",
        )
        check(mask == 5 and 0 < n <= width and sel == attn == n * 10, "paired QSA dispatch")
    slots = profile.slots(live.BUDGET)
    for first, end, actual, size, need in limits:
        check(
            end == actual == slots
            and 0 < first < end
            and profile.offset[end] - profile.offset[first]
            == size
            >= need
            > profile.offset[end] - profile.offset[first + 1],
            "physical loan extent",
        )
    if limits and plans[0][0] == 1:
        n = plans[0][1]
        w = plans[0][2]
        windows = (n + w - 1) // w
        prediction = profile.audit(
            live.BUDGET, limits[0], bridge[:windows], spans[:windows], traffic[:windows]
        )
        check(
            [q[1] for q in qsa[:windows]] == [min(w, n - i) for i in range(0, n, w)]
            and plans[0][4:] == (prediction["loan"], prediction["capacity"], prediction["loan"]),
            "cold PP plan",
        )
        print("cold PP", plans[0], prediction, flush=True)
    return plans, qsa


def capture_error(error, key):
    # Do not print HTTP headers or any generated content.
    fields = {
        k: str(error[k]).replace(key, "<key>")[:2048]
        for k in ("type", "code", "message")
        if isinstance(error, dict) and k in error
    }
    print("native SSE error", fields or type(error).__name__, flush=True)


def partial(policy, key, budget, reference, tap, i):
    if not policy.log.is_file() or not budget <= policy.log.stat().st_size <= public.CAP:
        print("no bounded native evidence", flush=True)
        return
    with policy.log.open("rb") as stream:
        stream.seek(budget)
        data = stream.read(public.CAP - budget).replace(key.encode(), b"<key>")
    wanted = structure(tap)
    actual = MARK.findall(data)
    diff = []
    for j, (tag, l, p, n, v, w) in enumerate(actual):
        point = (tag, int(l), int(p), int(n))
        if j >= len(wanted) or point != wanted[j]:
            print("partial sequence break", j, point, flush=True)
            break
        if point in reference and reference[point] != (v, w):
            diff.append((point, reference[point], (v, w)))
    print(
        "partial PP",
        i,
        "marks",
        len(actual),
        "last",
        actual[-1:],
        "changed",
        len(diff),
        diff[:3],
        flush=True,
    )
    for marker in (
        b"ROWPPARENA ",
        b"ROWSLAB ",
        b"ROWSLABDIFF ",
        b"ROWSLABINVALID ",
        b"ROWTOKENS ",
        b"ROWPRODUCT ",
        b"ROWBYTES ",
        b"ROWSWEEP ",
        b"ROWUPLOAD ",
        b"strata prefill: GDN_HASH ",
        b"ROWPROCESS ",
        b"strata serve: prompt ",
    ):
        lines = [s[:240] for s in data.splitlines() if s.startswith(marker)]
        print("partial status", marker, len(lines), lines[-1:], flush=True)
    for s in data.splitlines()[-48:]:
        if re.search(
            rb"error|failed|fatal|abort|exception|fault|invalid|terminate|what\(\)|watchdog|"
            rb"assertion|mismatch|ze_result|device lost|overflow|not finite|nonfinite|row input",
            s,
            re.I,
        ):
            print("native error", s[:400], flush=True)


def try_series(_, ids, overlay, *, transfer, baseline):
    tap = 2
    mode = 0
    policy = Policy(mode)
    policy.tap = tap
    policy.transfer = transfer
    check(overlay == public.live.packed.ORIGINAL, "original")

    def request(proc, key, pid, model):
        payload, sha, _ = row_long.fixture("summary", model, None, public.http.route, check)
        check((sha, len(payload)) == row_long.PINS["summary"], "prompt")
        # The unrelated small prompt cannot contain a 16K checkpoint.
        # It clears the preceding lineage through ordinary prefix mismatch.
        small = json.dumps(
            dict(
                model=model,
                messages=[{"role": "user", "content": "Count from zero."}],
                temperature=0,
                max_tokens=8,
                reasoning_budget_tokens=262144,
                answer_budget_tokens=131072,
                stream=False,
            )
        ).encode()

        def post(b):
            return urllib.request.Request(
                f"http://127.0.0.1:{public.api.PORT}/v1/chat/completions",
                data=b,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )

        rows = []
        matches = True
        budget = 0
        reference = baseline
        for i in range(RUNS):
            if i:
                with urllib.request.urlopen(post(small), timeout=180) as resp:
                    reply = json.load(resp)
                usage = reply["usage"]
                check(
                    len(reply["choices"]) == 1
                    and 0 < usage["prompt_tokens"] <= 64
                    and usage["prompt_tokens_details"]["cached_tokens"] == 0
                    and 0 < usage["completion_tokens"] <= 8,
                    "intervening turn",
                )
            try:
                result = row_long.stream(post(payload), check, on_error=lambda e: capture_error(e, key))
            except Exception:
                try:
                    partial(policy, key, budget, reference, tap, i)
                except Exception as exc:
                    print("partial observer failed", type(exc).__name__, flush=True)
                raise
            snap = public.api.metrics(key)
            current = snap["requests"][0]
            check(
                list(public.api.cpu_seconds(proc)) == [pid]
                and snap["totals"]["requests"] == 2 * i + 1
                and current["id"] not in {r["id"] for r in rows},
                "worker history",
            )
            usage = result["usage"]
            check(
                current["prompt_tokens"] == current["prompt_read"] == usage["prompt_tokens"] == 32769
                and current["reused"] == usage["prompt_tokens_details"]["cached_tokens"] == 0
                and current["output_tokens"] == usage["completion_tokens"]
                and current["engine_generated"] - current["output_tokens"] in (0, 1)
                and result["finish"] == "stop",
                "renewed input",
            )
            fingerprint = (
                usage["completion_tokens"],
                usage["completion_tokens_details"]["reasoning_tokens"],
                result["thought"],
                result["answer"],
            )
            rows.append(current)
            size = policy.log.stat().st_size
            check(budget <= size < public.CAP, "worker log")
            with policy.log.open("rb") as stream:
                stream.seek(budget)
                delta = stream.read(size - budget)
                latest = frames(delta)
            same = observe(delta, tap, reference, i)
            check(b"ROWSLAB" not in delta, "unexpected weight probe")
            budget = size
            check(len(latest) == 1, "one GDN boundary per full PP")
            diff = boundary(latest[-1])
            match = fingerprint == EXPECTED
            print(
                "renewed",
                transfer,
                i,
                match,
                diff,
                fingerprint[:2],
                current["drafts_accepted"],
                current["drafts_offered"],
                flush=True,
            )
            if not same or diff or not match:
                print("first change", transfer, i, b" ".join(latest[-1]), fingerprint, flush=True)
                matches = False
                break
        return rows, matches

    def review(data, profile, response):
        rows, matches = response
        count = 2 * len(rows) - 1
        check(
            not re.search(
                rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                rb"stall report|watchdog abort|^FATAL |^ERR |^ROWBYTEOK |^ROWBYTEDIFF |^Q4 routes |"
                rb"^strata decode timing:",
                data,
                re.I | re.M,
            ),
            "worker status",
        )
        plans, sweeps = verify_placement(data, profile, 16384, transfer)
        check(
            len(plans) == count
            and all(p[:4] == (1, 32765, 16384, 2048) for p in plans[::2])
            and all(not any(p) for p in plans[1::2])
            and [x[1] for x in sweeps] == [16384, 16381] * len(rows),
            "renewal plan",
        )
        limits, cmd, prompt = (
            [*re.findall(p, data, re.M)]
            for p in (rb"^ROWLIMIT .+$", rb"^ROWGEN .+$", rb"^strata serve: prompt .+$")
        )
        clocks = re.findall(rb"^ROWPROCESS .+$", data, re.M)
        check(
            len(limits) == len(cmd) == len(prompt) == count and len(clocks) == 5 * count,
            "one pass per request",
        )
        state = frames(data)
        check(
            len(state) == len(rows) and all(not boundary(h) for h in state[:-1]), "earlier recurrent drift"
        )
        check(data.count(b"ROWEDGE ") == len(rows) * len(structure(tap)), "observation total")
        check(b"ROWSLAB" not in data and b"ROWPRODUCT " not in data, "slab disabled")
        tags = data.split(b"ROWBYTES ")
        check(len(tags) == 160 * len(rows) + 1, "dispatch totals")
        for i, r in enumerate(rows):
            j = 2 * i
            row_long.reconcile(
                b"\n".join([limits[j], cmd[j], prompt[j], *clocks[5 * j : 5 * j + 5]]) + b"\n",
                r,
                check,
                reserve=0,
            )
            lines = b"".join(
                b"ROWBYTES " + v.split(b"\n")[0] + b"\n" for v in tags[1 + 160 * i : 161 + 160 * i]
            )
            proof.coverage(lines, mode, 0, (16384, 16381))
        print(
            "summary boundaries",
            transfer,
            len(rows),
            hashlib.sha256(b" ".join(state[0])).hexdigest(),
            flush=True,
        )
        check(not matches or len(rows) == RUNS, "early stop")
        return matches, len(rows)

    return public.drive(timing.pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)


def main():
    Policy(0).verify()

    def exercise(run):
        # Only the controller survives the process boundary. No native KV is shared.
        baseline = {}
        stopped = set()
        for i, transfer in enumerate(ORDER):
            if transfer in stopped:
                continue
            established = bool(baseline)
            print("transfer diagnostic worker", i, transfer, flush=True)
            ok, n = run(public.live.packed.ORIGINAL, test=try_series, transfer=transfer, baseline=baseline)
            print("transfer outcome", i, transfer, ok, n, flush=True)
            if not ok:
                stopped.add(transfer)
                if not established and n == 1:
                    baseline.clear()
        check(not stopped, ("changed prompt or generation", sorted(stopped)))
        print("transfer complete", len(ORDER) * RUNS, flush=True)

    public.live.main(exercise)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("PP renewal")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(8400)
        main()
        signal.alarm(0)
