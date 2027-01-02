"""Find the first observable boundary in a divergent Japanese reply.

All requests run through the real HTTP frontend. Only the private server
copy writes extra stamps. No new queue, transfer or graph is requested.
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import urllib.request

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import step_service as trial
from step_service import ROOT, LOCK, check, live, proof, unit
from bytes_time import pp_link, public, row_long, suite


ORDER = (-1, -2, -2, -1)
REPS = 5
BASELINE = (
    2246, 608, 1224, 2002,
    "faef15ed79d364a05167f37976d95819dbcac211c4d61ee7e3cadb26de5ac140",
    "c3843f634e4f6366e342ff30b65111f821c4147d2d861de7d6197881fd92308e",
)
FAILURE = (
    4601, 3103, 2921, 4185,
    "1fc9cdbe9efe7d8c4f4eb0ae03d5861ef991f7326c81ce8b6eb7f28e5924afc0",
    "1b1a881399aa37889a6c20d66c510367cfb0ab5c63e666daa65afcadb5243925",
)


def guard():
    rel = str(HERE.relative_to(ROOT))
    check(HERE.read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + rel), rel)
    trial.guard()


def instrument(code):
    # Match the existing row_http token observer. Bind input IDs separately
    # from limits so a service payload alone cannot establish a replay.
    emit = '        print("ROWGEN",*head.split()[:2],len(ids),flush=True)'
    mark = ('        print("ROWINPUT",__import__("hashlib").sha256('
            '",".join(map(str,ids)).encode()).hexdigest(),flush=True)')
    token = '                    t = int(line[2:])\n                    if want_lp:'
    check(code.count(emit) == code.count(token) == 1 and "ROWINPUT" not in code, "private entry")
    return code.replace(emit, emit + "\n" + mark).replace(
        token, token.replace("if want_lp:", 'print("ROWID",t,flush=True)\n                    if want_lp:')
    )


class Stage(trial.Group):
    def guard(self):
        guard()

    def configure(self, args, child):
        super().configure(args, child)
        check(self.mode_step in (-2, -1) and proof.OPTION not in child
              and child["STRATA_ROW_PP_BCS"] == "2"
              and not {"STRATA_STATE_HASH_GDN", "STRATA_LAYER_HASH_FILE", "STRATA_QWEN4_DECODE_ROUTES",
                       "STRATA_DOORBELL_CHECK", "STRATA_STATE_HASH", "STRATA_ROW_PP_HOST_TRACE"}.intersection(child),
              "cold comparison controls")
        temp = Path(child["HOME"])
        self.path = temp / "layers"
        check(not self.path.exists() and not self.path.is_symlink(), "new trace")
        child.update(STRATA_STATE_HASH_GDN="1", STRATA_LAYER_HASH_FILE=str(self.path),
                     STRATA_QWEN4_DECODE_ROUTES="1")
        entry = temp / "terminal/serve/server.py"
        check(entry.is_file() and not entry.is_symlink() and entry.resolve().is_relative_to(temp.resolve()),
              "private observer path")
        self.expected = instrument(entry.read_text())
        entry.write_text(self.expected)
        self.entry = entry
        self.private()

    def private(self):
        check(self.entry.read_text() == self.expected, "private observer changed")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def send(key, data):
    return urllib.request.Request(
        f"http://127.0.0.1:{public.api.PORT}/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )


def primer(key, model):
    # A different initial role clears live continuation and prefix
    # checkpoints. The native PP report must still prove zero reuse.
    data = json.dumps(dict(
        model=model, messages=[dict(role="system", content="Write one word."),
                               dict(role="user", content="Name a color.")],
        temperature=0, max_tokens=8, reasoning_budget_tokens=262144,
        answer_budget_tokens=131072, stream=True, stream_options={"include_usage": True},
    ), sort_keys=True).encode()
    with urllib.request.urlopen(send(key, data), timeout=180) as response:
        total = 0
        for line in response:
            total += len(line)
            check(total < 1 << 20, "primer size")
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"data:"):
                check("error" not in json.loads(line[5:]), "primer response")
        else:
            raise RuntimeError("incomplete primer")


def streams(proc, key, pid, model, stage):
    api = public.api
    wire, code, _ = row_long.fixture("ja", model, None, public.http.route, check)
    check((code, len(wire)) == row_long.PINS["ja"], "actual input")
    seen = []
    results = []
    for i in range(REPS * 2 - 1):
        check(stage.log.stat().st_size < 48 << 20 and proc.poll() is None, "attempt budget")
        if i & 1:
            primer(key, model)
        else:
            time.sleep(2.2)
            before = suite.load_counters(pid)
            received = {"reasoning_content": bytearray(), "content": bytearray()}
            rsp = row_long.stream(send(key, wire), check, received=received,
                                  on_error=lambda e: stage.report_error(e, key))
            suite.pressure(before, suite.load_counters(pid))
        snap = api.metrics(key)
        row, *rest = snap["requests"]
        check(list(api.cpu_seconds(proc)) == [pid] and snap["totals"]["requests"] == i+1
              and [r["id"] for r in rest] == seen[::-1] and row["id"] not in seen, "one worker")
        seen.append(row["id"])
        print("request", i, row["prompt_tokens"], row["reused"], row["engine_generated"],
              row["drafts_accepted"], row["drafts_offered"], flush=True)
        if i & 1:
            check(0 < row["prompt_tokens"] < 65 and 0 < row["engine_generated"] <= 8, "primer shape")
            continue
        u = rsp["usage"]
        n = row["engine_generated"]
        check(row["reused"] == u["prompt_tokens_details"]["cached_tokens"] == 0
              and row["prompt_tokens"] == row["prompt_read"] == u["prompt_tokens"] == 32769
              and u["completion_tokens"] == row["output_tokens"]
              and n - row["output_tokens"] in (0, 1) and 1000 <= n <= 16384
              and rsp["finish"] == row["finish"] == "stop", "full cold replay")
        actual = (row["output_tokens"], u["completion_tokens_details"]["reasoning_tokens"],
                  row["drafts_accepted"], row["drafts_offered"], rsp["thought"], rsp["answer"])
        src = received["reasoning_content"]
        check(digest(src) == actual[-2] and digest(received["content"]) == actual[-1], "stream")
        print("response", i//2, *actual, "reference", int(actual == BASELINE),
              "incident", int(actual == FAILURE), flush=True)
        results.append((row, actual, [digest(src[j:j+16]) for j in range(0,len(src),16)]))
    return results


def logical(routes, hosts):
    """Only compare activations published when at least one expert missed."""
    check(len(routes) == len(hosts) > 40 and len(routes) % 40 == 0, "layer coverage")
    steps, order, present, ids, inputs = [], [], [], [], []
    for j, ((layer, size, codes), line) in enumerate(zip(routes, hosts, strict=True)):
        l = j % 40
        m, k, n, *h = line.split()
        if not l:
            steps.append(int(size))
            index = int(m)
        t = steps[-1]
        v = [int(y, 16) for y in codes.split()]
        check(int(m) == index and int(k) == int(layer) == l and int(size) == int(n) == t
              and 1 <= t <= 8 and len(h) == 4 and all(re.fullmatch(rb"[a-f0-9]{16}", s) for s in h)
              and len(v) == 8*t and max(v) < 512
              and all(len({u & 255 for u in v[i:i+8]}) == 8 for i in range(0,8*t,8)), "layer fields")
        order.append(bytes([l, t, *(u & 255 for u in v)]))
        present.append(bytes(u >> 8 for u in v))
        ids.append(h[1])
        inputs.append(h[0] if 0 in present[-1] else None)
    check(steps[:2] == [3, 1], "PP suffix and first TG width")
    return steps, order, present, ids, inputs


def mismatch(a, b, *, published=False):
    for i, (x, y) in enumerate(zip(a, b)):
        if published and (x is None or y is None):
            continue
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def examine(key, base, row, result, blocks, frame, raw, host, prompt):
    clocks = re.findall(rb"^ROWPROCESS .+$", frame, re.M)
    row_long.reconcile(raw + b"\n" + frame, row, check, reserve=0)
    check(len(clocks)==5, "phase counters")
    tags, = re.findall(rb"^strata prefill: GDN_HASH ([0-9a-f ]+)$", frame, re.M)
    gdn = tags.split()
    check(len(gdn) == 30 and all(len(x)==4 for x in gdn), "GDN map")
    tokens = list(map(int,re.findall(rb"^ROWID (\d+)$", raw, re.M)))
    routes = re.findall(rb"^Q4 routes (\d+) (\d+)((?: [0-9a-f]{4})+)$", frame, re.M)
    check(len(tokens)==row["engine_generated"] and max(tokens)<248320, "generated IDs")
    steps, order, present, ids, inputs = logical(routes, host)
    w = len(steps)-1
    check(w + row["drafts_accepted"] - len(tokens) in (0, 1)
          and sum(t-1 for t in steps[1:]) == row["drafts_offered"], "draft counts")
    candidate = (prompt, result, gdn, tokens, order, ids, inputs, steps, present, blocks)
    if not base:
        base.extend(candidate)
    check(prompt == base[0], "native prompt mismatch")
    # Window i corresponds to indices [40*i,40*i+40) in the layer stream.
    # For width changes the two traces stop being directly comparable.
    positions = [mismatch(a,b,published=i==6)
                 for i,(a,b) in enumerate(zip(base,candidate,strict=True)) if i>=2]
    first = positions[0]
    if first>=0:
        print("state", key, first+first//3, base[2][first].decode(), gdn[first].decode(), flush=True)
    n_common = sum(x is not None and y is not None
                   for x,y in zip(base[6][:80],inputs[:80],strict=True))
    marks = [digest(b"".join(a)) for a in (gdn,order[:40],order[40:80],ids[:40],ids[40:80])]
    print("witness", key, w, n_common, *positions, "stamps", *marks, flush=True)
    # Different placements can change which activations the CPU sees.
    # Require all common X and the full logical route and ID sequences.
    return (result==BASELINE and all(x==-1 for x in positions[:6]+positions[7:]))


def trial_service(_, unused, overlay, *, serial, mode, reference):
    check(overlay == live.packed.ORIGINAL, "fitted row-v1")
    stage = Stage(mode, "ja", False, {})

    def request(*args):
        return streams(*args, stage)

    def inspect(data, profile, rows):
        stage.private()
        print("coverage",len(data),data.count(b"ROWINPUT "),data.count(b"ROWID "),
              data.count(b"Q4 routes "),data.count(b"strata prefill: GDN_HASH "),
              data.count(b"ROWMIX "),flush=True)
        check(not re.search(rb"device lost|ZE_RESULT_ERROR|checksum mismatch|checkpoint .* skipped|"
                            rb"stall report|watchdog abort|^FATAL |^ERR |^ROWSTEPFAULT|^ROWTGSTEP |"
                            rb"^ROWBASESTEP |^ROWREG|^ROWSTEPCHECK |^ROWSLABINVALID |OVERFLOW",
                            data, re.I | re.M), "worker")
        plans, traffic = public.prefill(data,profile,32765)
        check(len(rows)==len(traffic)==REPS and len(plans)==REPS*2-1
              and all(t[:4]==(1,32765,32765,2048) if j%2==0 else not any(t)
                      for j,t in enumerate(plans)), "cold and tiny reads")
        check(all(t==(5,32765,327650,327650) for t in traffic), "QSA shape")
        check(re.findall(rb"^ROWMIX (.+)$",data,re.M)==[b"3 0 0 32765 1200 80 0"]*REPS, "PP mixer")
        prompts = re.findall(rb"^ROWINPUT ([a-f0-9]{64})$",data,re.M)
        meta = re.findall(rb"^ROW(?:LIMIT|GEN|ID) .+$",data,re.M)
        groups = [b"ROWLIMIT "+z for z in b"\n".join(meta).split(b"ROWLIMIT ")[1:]]
        ends = list(re.finditer(rb"^strata serve: prompt .+\n",data,re.M))
        check(len(groups)==len(ends)==len(prompts)==len(plans), "protocol markers")
        check(stage.path.is_file() and not stage.path.is_symlink() and stage.path.stat().st_size<public.CAP,
              "trace size")
        host = stage.path.read_bytes().splitlines()
        cursor = start = 0
        ok = True
        print("native prompt",prompts[0].decode(),flush=True)
        for j,end in enumerate(ends):
            frame = data[start:end.end()]
            size = len(re.findall(rb"^Q4 routes ",frame,re.M))
            check(size%40==0 and size>0 and cursor+size<=len(host), "route count")
            if not j%2:
                # The server markers and native log are in separate streams.
                # Do not mix server lines into the first worker slice.
                frame = re.sub(rb"^ROW(?:LIMIT|GEN|ID) .+\n",b"",frame,flags=re.M)
                same = examine(f"{serial}.{j//2}",reference,*rows[j//2],frame,groups[j],
                               host[cursor:cursor+size],prompts[j])
                ok = ok and same
            start, cursor = end.end(), cursor+size
        check(cursor==len(host), "consumed layer file")
        return ok

    return public.drive(pp_link.CAPACITY,overlay,16384,request,inspect,instrument=stage)


def checks():
    check(mismatch([1,None,3],[1,2,3],published=True)==-1 and
          mismatch([1,None,3],[1,2,4],published=True)==2 and mismatch([1],[1,2])==1, "compare")
    routes, hosts = [], []
    for w, n in enumerate((3,1)):
        for l in range(40):
            codes = b"".join(b" %04x" % j for j in range(8))*n
            routes.append((str(l).encode(),str(n).encode(),codes))
            hosts.append(b"%d %d %d"%(w,l,n) + b" 0000000000000000"*4)
    check(logical(routes,hosts)[0]==[3,1], "sample windows")
    for bad, lines in ((routes[:-1],hosts), (routes[1:]+routes[:1],hosts), (routes,hosts[::-1])):
        try:
            logical(bad,lines)
        except RuntimeError:
            continue
        raise RuntimeError("bad layer trace accepted")


def main():
    checks()
    guard()
    proof.guard(full=True)
    outcomes = []
    def compare(run):
        ref = []
        for serial, mode in enumerate(ORDER,1):
            check(signal.getitimer(signal.ITIMER_REAL)[0]>2300, "trial time")
            print("case",serial,mode,flush=True)
            same = run(live.packed.ORIGINAL,test=trial_service,serial=serial,mode=mode,reference=ref)
            outcomes.append(same)
            print("localized",serial,mode,same,flush=True)
    live.main(compare)
    proof.guard(full=True)
    guard()
    print("worker checks",outcomes,flush=True)
    check(len(outcomes)==len(ORDER) and all(outcomes),"diagnostic response or state difference")


if __name__=="__main__":
    def expire(*_):
        raise TimeoutError("Japanese reproduction")
    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM,expire)
        signal.alarm(11800)
        main()
        signal.alarm(0)
