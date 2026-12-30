"""Check PP window width and QSA independently, including checkpoint use and STOP."""

import fcntl
import hashlib
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fitted_build as build
import shift_proof as shift
import mid_trial as mid
import wide_trial as wide
from fitted_build import LOCK, ROOT, check, pp_link, unit
from mid_trial import ColdProfile, cold, live

FILES = tuple(str(Path(p).resolve().relative_to(ROOT)) for p in (
    __file__, cold.__file__, mid.__file__, mid.turns.__file__, wide.__file__, shift.__file__,
    shift.base.__file__, live.__file__, live.context.__file__, HERE / "residency.py",
))
REVISION = "af8991ffc755784af26a8cf8c56a9d8b5d700683"
PRODUCTS = {
    "generate.cpp": [1035632, "725cddfb95d92f220e186fcc1a9d08e820154cc337345627f3aee6dd31ac551a"],
    "generate.o": [2427232, "583032e9967536d9f4db5530befd66eadf9806d85ee381804367838418c29592"],
    "prefill.cpp": [551241, "858ee332d4e014fc5fda3d1f6cb6528ba8d3239b6f1b251663d950988ffa146d"],
    "prefill.o": [1555328, "b4836ae3f85b5a20d49d31586c986b511f78bd654a340bcbf48b4f88f7250d49"],
    "qsa_prompt_attn_esimd.dp.cpp": [63082, "9b408a9b82d8f9e279e89b9a206084b487e31a6c1b4ef2912d1cc64eeb2ca17d"],
    "qsa_prompt_attn_esimd.dp.o": [1362816, "49ebf14ac936617db8b0cd4af649d8c40e6c018e94b7ff0c5b084e9c3c1a2253"],
    "strata": [172472608, "deee0c1b33c01d4f0485b26b47141504c67c94f0b98185aebc79352726dfbb1c"],
}
OPTION = shift.OPTION


def work():
    return Path(os.environ["STRATA_ROW_FITTED"]).resolve(strict=True)


def guard():
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    build.identity(work(), REVISION, PRODUCTS)
    shift.verify_dispatch(work())


def configure(args, child, mode, kernel, audit, *, limited=False, expected=None):
    check(mode in (0, 1, 2) and kernel in (0, 1, 2, 3, 4, 5) and (not audit or kernel == 5),
          "PP configuration")
    check(args[0] == (work() if expected is None else expected) / "strata" and args[args.index("--prompt-cache")+1] == "2"
          and args[args.index("--kv")+1] == "nvfp4" and child["STRATA_QWEN4_PREFILL_QSA"] == "5"
          and child["STRATA_QWEN4_LM_MAX_W"] == "16384"
          and args[args.index("--kv-resident")+1] == "20480"
          and args[args.index("--max-context")+1] == "1048576"
          and args[args.index("--pcie-frac")+1] == "0" and args[args.index("--adapt-async")+1] == "0"
          and not set(args).intersection(("--adapt-every", "--adapt-swaps", "--adapt-decay"))
          and child["STRATA_ROW_PLANES"] == "7" and child["STRATA_QWEN4_PREFILL_GDN"] == "2"
          and child["STRATA_ROW_POOL"] == "4" and child["STRATA_SH_STREAM"] == "0"
          and child["STRATA_ROW_PP_BCS"] == "2", "production PP")
    check(not any(k.startswith(("STRATA_ROW_PP_MID", "STRATA_ROW_PP_PIN", "STRATA_ROW_PP_DRAIN",
                                "STRATA_ROW_PP_E2M1", "STRATA_ROW_PP_HOST", "STRATA_KV_PREFETCH",
                                "STRATA_KV_STAGE_OWN")) for k in child), "unexpected PP override")
    child.update(STRATA_ROW_PP_MID=str(mode), STRATA_QWEN4_LM_MAX_W="16384" if limited else "32768",
                 STRATA_ROW_PP_SHIFT=str(kernel), STRATA_ROW_PP_SHIFT_CHECK=str(int(audit)))


def coverage(frame, mode, kernel, audit, n, *, limited=False):
    wide_path = mode == 2 and not limited
    lengths = (n,) if wide_path else (16384, n - 16384)
    wide_rows = live.numbers(frame, rb"^ROWWIDE (\d+) (\d+) (\d+) (\d+)$")
    check(wide_rows == ([(n, int(wide_path), lengths[0], 2048)] if mode == 2 else []),
          ("PP eligibility", wide_rows))
    mid.witness(frame, mode if not limited else 0)
    shift.base.coverage(frame, kernel, int(audit), lengths, steps=True)
    shift.shift_coverage(frame, audit, lengths)
    print("PP schedule", mode, kernel, int(audit), *lengths, flush=True)


def probe(_, ids, overlay, *, action, mode, kernel, projection=None, mask=0):
    role = projection if projection is not None else sys.modules[__name__]
    role.guard()
    check(projection is not None or mask == 0, "projection worker")
    check(overlay == live.packed.ORIGINAL and len(ids) == 4101, "input assets")
    args, child = cold.arguments(role.work(), True)
    check(OPTION not in child and OPTION + "_CHECK" not in child, "kernel override")
    audit = action == "all"
    limited = action == "limited"
    configure(args, child, mode, kernel, audit, limited=limited, expected=role.work())
    if projection is not None:
        projection.select(child, mask)
    profile, wire = ColdProfile(live.PROFILE), cold.request()
    if action == "layer_stop":
        child["STRATA_ROW_PP_MID_INTERRUPT"] = "1"
    if action == "drain_stop":
        child["STRATA_ROW_PP_DRAIN_INTERRUPT"] = "1"
    target = payload = None
    print("check", action, mode, kernel, flush=True)
    with os.fdopen(os.memfd_create("fitted-prefix"), "w+b") as dump:
        child["STRATA_ROW_PP_MID_FD"] = str(dump.fileno())
        with live.worker(args, child, (dump.fileno(),)) as (session, startup):
            pp_link.public.boot(startup, profile)
            if action == "layer_stop":
                mid.interrupt(session, wire)
            elif action == "drain_stop":
                wide.stop_after_layers(session, wire)
            elif action == "decode_stop":
                mid.after_publication(session, wire, profile)
            elif action != "fresh":
                check(action in ("all", "ordinary", "limited"), "action")
                lengths = (32764,) if mode == 2 and not limited else (16384, 16380)
                target, data, _ = cold.cold(session, wire, profile, True, lengths)
                coverage(data, mode, kernel, audit, 32764, limited=limited)
                if projection is not None:
                    projection.counts(data, mask, lengths)
            restore = action not in ("fresh", "drain_stop", "layer_stop")
            result = mid.branch(session, wire, mid.MID if restore else 0)
        if restore and mode and not limited:
            check(dump.tell() == 66179112, "prefix extent")
            dump.seek(0)
            payload = dump.read()
            sha = hashlib.sha256(payload).hexdigest()
            check(sha == "9bc2feaed2963aa3be6a3676642f7f34856ed85ed411ef487a7cbaf63f7c5555",
                  "prior checkpoint bytes")
            print("prefix", sha, flush=True)
        else:
            check(dump.tell() == 0, "unexpected publication")
    check(wire == cold.request(), "changed input assets")
    role.guard()
    return target, result, payload


def sessions(run):
    expected = {}
    for action, mode, kernel in (
        ("fresh", 0, 0), ("ordinary", 1, 0), ("all", 2, 5),
        ("limited", 2, 5), ("ordinary", 2, 0), ("ordinary", 2, 1), ("ordinary", 2, 5),
        ("layer_stop", 2, 5), ("drain_stop", 2, 5), ("decode_stop", 2, 5),
    ):
        check(signal.getitimer(signal.ITIMER_REAL)[0] > 1600, "probe budget")
        frame = run(live.packed.ORIGINAL, test=probe, action=action, mode=mode, kernel=kernel)
        for k, value in zip(("target", "branch", "prefix"), frame, strict=True):
            if value is not None:
                check(value == expected.setdefault(k, value), k + " changed")
        print("passed", action, mode, kernel, flush=True)
    check(set(expected) == {"target", "branch", "prefix"}, "verification coverage")


if __name__ == "__main__":
    def expire(*_):
        raise TimeoutError("fitted PP coverage")

    os.umask(0o077)
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(14400)
        guard()
        live.main(sessions)
        guard()
        signal.alarm(0)
        print("Fitted PP audit complete", flush=True)
