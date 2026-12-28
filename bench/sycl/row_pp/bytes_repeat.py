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
ORDER = (2, 0, 0, 2)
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


def try_series(_, ids, overlay, *, mode):
    policy = Policy(mode)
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
            result = row_long.stream(post(payload), check)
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
                latest = frames(stream.read(size - budget))
            budget = size
            check(len(latest) == 1, "one GDN boundary per full PP")
            diff = boundary(latest[-1])
            match = fingerprint == EXPECTED
            print(
                "renewed",
                mode,
                i,
                match,
                diff,
                fingerprint[:2],
                current["drafts_accepted"],
                current["drafts_offered"],
                flush=True,
            )
            if diff or not match:
                print("first change", mode, i, b" ".join(latest[-1]), fingerprint, flush=True)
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
        plans, sweeps = public.prefill(data, profile, 16384)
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
            mode,
            len(rows),
            hashlib.sha256(b" ".join(state[0])).hexdigest(),
            flush=True,
        )
        check(matches and len(rows) == RUNS, "changed prompt state or generation")

    public.drive(timing.pp_link.CAPACITY, overlay, 16384, request, review, instrument=policy)


def main():
    Policy(0).verify()

    def exercise(run):
        for i, mode in enumerate(ORDER):
            print("renewal worker", i, mode, flush=True)
            run(public.live.packed.ORIGINAL, test=try_series, mode=mode)
        print("renewal complete", len(ORDER) * RUNS, flush=True)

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
