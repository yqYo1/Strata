"""Compare PP attention selection and KV representation on the same 1M worker."""

from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import re
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_link
import pp_cold as cold
from dual_http import boot, live
from row_pp.residency import ColdProfile
from run import LOCK, ROOT, check, git


def guard():
    pp_link.inputs()
    for path in (Path(__file__), Path(cold.__file__), HERE / "residency.py", Path(live.context.__file__),
                 Path(live.__file__), Path(pp_link.__file__)):
        path = path.resolve()
        check(path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))), path)


def launch(_work, ids, overlay, *, variant, audit, reference=None):
    guard()
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "input assets")
    kv, qsa = {"paired": ("nvfp4", 5), "plain": ("nvfp4", 4), "byte": ("int8", 4)}[variant]
    args, child = cold.arguments(pp_link.CAPACITY, audit)
    for option, value in (("--prompt-cache", "2"), ("--kv", "nvfp4"), ("--kv-resident", "20480"),
                          ("--pcie-frac", "0"), ("--max-context", "1048576"), ("--draft-conf", "0.4")):
        check(args.count(option) == 1 and args[args.index(option)+1] == value, option)
    check(child.get("STRATA_ROW_MIXED_AUDIT") == "1" and child.get("STRATA_ROW_PROCESS_CPU") == "1",
          "per-request marker and phase accounting")
    check(child["STRATA_QWEN4_PREFILL_QSA"] == "5" and child["STRATA_ROW_PP_BCS"] == "2"
          and child["STRATA_QWEN4_PREFILL_GDN"] == "2" and child["STRATA_ROW_PLANES"] == "7"
          and child.get("STRATA_PROMPT_ATTN_ESIMD", "1") == "1" and child.get("STRATA_ESIMD_LV", "2") == "2"
          and child.get("STRATA_PROMPT_ATTN_UNION", "0") == "0"
          and not any(k in child for k in ("STRATA_ROW_PV", "STRATA_QWEN4_QSA_CHECK",
                                           "STRATA_ESIMD_DBG", "STRATA_KV_PREFETCH",
                                           "STRATA_KV_ROT", "STRATA_PROMPT_ATTN_OLD",
                                           "STRATA_KV_STAGE_OWN")), "attention controls")
    args[args.index("--kv")+1] = kv
    child["STRATA_QWEN4_PREFILL_QSA"] = str(qsa)
    profile = ColdProfile(live.PROFILE)
    print("KV arm", variant, kv, qsa, int(audit), flush=True)
    with ExitStack() as retained:
        with live.worker(args, child) as (session, startup):
            boot(startup, profile)
            (gib,) = re.findall(rb"the K/V in (\d+\.\d+) GiB of pinned RAM", startup)
            check(abs(float(gib) - (5.625 if kv == "nvfp4" else 10.3125)) <= 0.0051, "pinned KV size")
            print("KV GiB", float(gib), flush=True)
            witness = []
            state, data, elapsed = cold.cold(session, cold.request(), profile, audit, (16384, 16380),
                                             kv=kv, qsa=qsa, witness=witness)
            check(data.count(b"strata: prompt attention on the " + kv.encode() + b" DPAS (ESIMD)\n") == 1,
                  "ESIMD route entry")
            # The engine reports counters on stderr when it shuts down.
            # Read the same anonymous file after the worker checks QUIT.
            tail = retained.enter_context(os.fdopen(os.dup(session.log.fileno()), "rb", buffering=0))
            start = session.offset
        length = os.fstat(tail.fileno()).st_size - start
        check(0 <= length < (64 << 20), "shutdown log length")
        after = os.pread(tail.fileno(), length, start)
        check(len(after) == length, "shutdown log read")
        (traffic,) = re.findall(rb"^strata serve: KV streaming: (.+)$", data + after, re.M)
        check(re.fullmatch(rb"\d+\.\d+% of [1-9]\d* block reads hit VRAM, \d+\.\d+ MiB requested from RAM",
                           traffic), "KV streaming accounting")
        print("KV streaming counters", variant, traffic.decode(), flush=True)
    guard()
    ((generation, clocks, layout),) = witness
    pp, refill, gap, tg = (phase[0] for phase in clocks)
    check(pp + refill == elapsed, "PP clock sum")
    print("KV breakdown", variant, pp, refill, gap, tg, layout["loan"], 2 * layout["sent"], flush=True)
    if audit:
        return generation, state
    check(generation == reference and state is None, "timed generation")
    return pp, refill, gap, tg


def series(run):
    states = {}
    for v in ("paired", "plain", "byte", "byte"):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 1200, "audit budget")
        s = run(live.packed.ORIGINAL, test=launch, variant=v, audit=True)
        key = "int8" if v == "byte" else "nvfp4"
        check(s[1] is not None and s == states.setdefault(key, s), "state, routes or placement")
    left, right = (states[k][0][-1] for k in ("nvfp4", "int8"))
    diff = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
    print("KV first token difference", diff[0] if diff else None, flush=True)
    times = {v: [] for v in ("paired", "plain", "byte")}
    for v in ("paired", "plain", "byte", "byte", "plain", "paired"):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 1200, "timing budget")
        elapsed = run(live.packed.ORIGINAL, test=launch, variant=v, audit=False,
                      reference=states["int8" if v == "byte" else "nvfp4"][0])
        times[v].append(elapsed)
    for k, values in times.items():
        print("KV phase us", k, values, "PP with refill", [r[0] + r[1] for r in values], flush=True)


if __name__ == "__main__":
    def expired(*_):
        raise TimeoutError("KV comparison")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(12600)
        guard()
        live.main(series)
        guard()
        signal.alarm(0)
        print("KV comparison complete", flush=True)
