"""Check prefix release during a matched live DFlash2 conversation switch."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_horizon_restore as horizon
import dflash2_prefill_ple_prefix_context as physical

restore = horizon.restore
timing, bank, require = physical.timing, physical.bank, physical.require
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_prefill_ple_prefix_restore_v1"
ROOT = bank.B / KEY.replace("_", "-")
ORDER = ("host", "direct", "prefix-release")
FLOOR = 24 << 10
FLOOR_OPT = "--conversation-cache-min-free-mib"
RELEASED = "strata prefill PLE prefix released: reason=conversation_host_headroom"
PLAN = dict(
    order=list(ORDER), prefix=restore.PREFIX, fresh_suffix=restore.SUFFIX, floor_mib=FLOOR,
    scope="Use the existing conversation floor to exercise the release while parking the initial conversation.",
    gates="Prepare the 20 GiB prefix at server readiness only in the enabled arm. "
          "Observe its release during the first park before snapshot publication. "
          "Require target-only RAM RESTORE, mode-16 whole-request Direct I/O, matched state, "
          "output IDs and KV work. Both arms use the same floor.",
    limits="The floor is inside the previously measured with-prefix and direct headroom interval. "
           "Actual release and snapshot admission must both be observed on this workload. "
           "This correctness run does not qualify timing or sustained decode.",
)


def prerequisites():
    native = physical.native_build()
    context = bank.previous.read(physical.ROOT / "record.json")
    recorded = physical.basis.validation.committed(bank.RESULT, (physical.KEY,))
    build_identity = bank.signature(physical.successor.builder.compact(native))
    require(timing.wait.retained.closed(context, "closed") and physical.basis.compact(context) == recorded
            and all(context["outcomes"][name]["final_slot_consumed"] for name in ("full-copy", "full-prefix"))
            and context["outcomes"]["full-prefix"]["prefix_at_mode2_entry"]
            and context["native_build_sha256"] == build_identity, "finish the same-build physical pair first")

    workload = timing.SPEED_ROOT / "record.json"
    speed = bank.previous.read(workload)
    memory = bank.previous.read(timing.ROOT / "record.json")
    require(bank.sha(workload) == physical.successor.TIMING_SHA
            and bank.sha(timing.ROOT / "record.json") == timing.RESIDENCY_SHA
            and timing.wait.retained.closed(memory, "closed") and memory["decision"]["co_residency_passed"],
            "require the sealed timing and RAM observations")
    direct, prefix = memory["processes"]
    require(direct["arm"] == "direct" and prefix["arm"] == "prefix"
            and max(w["end_available"] for w in prefix["host_memory"]) < (FLOOR << 20)
                < min(w["min_available"] for w in direct["host_memory"]),
            "the chosen floor must lie inside the observed host-headroom interval")
    baseline = dict(speed, binary=native["binaries"]["strata"], native_source_commit=native["native_source_commit"],
                    native_build_sha256=build_identity)
    return native, baseline, physical.successor.TIMING_SHA


def command(peer, row):
    argv = peer.argv(row)
    require(argv.count(FLOOR_OPT) == 1, "expected one conversation floor")
    index = argv.index(FLOOR_OPT) + 1
    require(argv[index] == "4096", "the inherited host floor changed")
    argv[index] = str(FLOOR)
    return argv


def environment(row, case):
    baseline = horizon.environment(row, dict(case, name="stock"))
    require(timing.SELECTOR not in baseline, "unexpected inherited RAM prefix selector")
    return dict(baseline, **{timing.SELECTOR: "20480" if case["name"] == "prefix-release" else "0"})


def inspect(peer, log, pid, arm, requests, row):
    result = horizon.inspect(peer, log, pid, "stock", requests, row)
    enabled = arm == "prefix-release"
    markers = [line for line in log.splitlines() if line.startswith(timing.PREPARE_MARKER)]
    require(timing.READ_MARKER not in log and physical.RELEASED not in log
            and len(markers) == int(enabled) and log.count(RELEASED) == int(enabled),
            "the release or Direct I/O path differs")
    if enabled:
        prepared = re.fullmatch(timing.PREPARE_MARKER + r"requested_mib=20480 prepared=1 prepare_s=(\d+\.\d{3}) detail=",
                                markers[0])
        first_state = log.find(f"strata serve: STATE_HASH L={restore.PREFIX} ")
        release = log.find(RELEASED)
        parked = log.find(f"strata serve: conversation cache: parked {restore.PREFIX} tokens ")
        require(prepared and 0 <= first_state < release < parked,
                "the initial conversation did not release and publish the snapshot in order")
        result.update(prefix_prepare_s=float(prepared[1]), released_during_first_park=True)
    return result


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    require(sys.executable == physical.basis.reference.model.PYTHON and action in ("prepare", *ORDER),
            "select one restore stage with the pinned interpreter")
    with (bank.B / "owned-v0141-measurement.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        prepare, run = restore.experiment(
            key=KEY, root=ROOT, order=ORDER, plan=PLAN, physical_key=physical.KEY, selector=timing.SELECTOR,
            prerequisites=prerequisites, launch_environment=environment, inspect_result=inspect,
            extra_sources=(THIS, physical.THIS, physical.successor.THIS, timing.THIS, horizon.THIS),
            launch_command=command,
        )
        prepare() if action == "prepare" else run(action)
