"""Verify the prepared PLE mapping's lifetime at the live DFlash2 handoff."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_release_build as build

bank, timing, require = build.bank, build.timing, build.require
budget, grouped = timing.budget, build.grouped
KEY = "dflash2_prefill_ple_prefix_handoff_v1"
ROOT = bank.B / KEY.replace("_", "-")
THIS = str(Path(__file__).resolve().relative_to(bank.P))
ORDER = ("retain", "release")
SELECTOR = "STRATA_SYCL_PREFILL_PLE_RELEASE_BEFORE_DECODE"
RELEASE = "strata prefill PLE prefix released: "
HANDOFF = RELEASE + "reason=decode_handoff"
ACTIVATE = "strata DFlash2: eager, "
PREFILL_DONE = "strata MoE split complete: "


def residence_reference():
    path = timing.ROOT / "record.json"
    require(bank.sha(path) == timing.RESIDENCY_SHA, "the archived V2 residency result changed")
    row = bank.previous.read(path)
    historical = bank.previous.historic(timing.RESIDENCY_COMMIT, timing.KEY)
    require(timing.wait.retained.closed(row, "closed") and timing.experiment().compact(row) == historical
            and row["decision"] == timing.decision(row["processes"]), "recover the original diagnostic inputs")
    return row


def baseline():
    native = bank.previous.read(build.ROOT / "record.json")
    require(timing.wait.retained.closed(native, "built"), "require the coherent release build")
    build.context().check(native)
    host_sha = build.host_controller().checked_host(native)
    trace = bank.previous.read(build.TRACE_ROOT / "record.json")
    committed = grouped.validate.committed(bank.RESULT, (build.TRACE_KEY,))
    require(timing.wait.retained.closed(trace, "taps_passed")
            and committed == {k: v for k, v in trace.items() if k != "environment"}
            and trace["build_sha256"] == bank.signature(build.builder.compact(native))
            and trace["plans"][0]["commands"][0]["binary"] == native["binaries"]["sycl_dflash2_test"],
            "require the exact committed traced fixture")

    reference = residence_reference()
    transient = {"stage", "source_commit", "sources", "host_passed", "ownership_closed", "active", "passed",
                 "complete", "plans", "processes", "budgets", "plan", "host_results", "decision"}
    selected = {key: value for key, value in reference.items() if key not in transient}
    require(reference["boot"] == trace["boot"] and reference["driver"] == trace["driver"],
            "the host-memory comparison changed platform")
    return dict(selected, binary=native["binaries"]["strata"], native_source_commit=build.SOURCE,
                native_build_sha256=trace["build_sha256"], native_context_qualified=False,
                trace_result_sha256=bank.signature(committed), release_host_proof_sha256=host_sha,
                residency_result_commit=timing.RESIDENCY_COMMIT, residency_result_sha256=timing.RESIDENCY_SHA)


class HandoffMemory(budget.HostSamples):
    def __init__(self, identity, present_at_start, present_at_end):
        super().__init__(identity)
        self.present_at_start = present_at_start
        self.present_at_end = present_at_end

    def start(self):
        self.at_start = timing.read_prefix_smaps(self.identity, self.present_at_start)
        super().start()

    def finish(self):
        result = super().finish()
        result.update(prefix_start=self.at_start, prefix_end=timing.read_prefix_smaps(self.identity, self.present_at_end))
        require(result["maxima"]["VmSwap"] == 0 and result["min_available"] >= budget.HOST_RESERVE,
                "native swapping or the sampled physical RAM floor failed")
        return result


def request_route(text, plan):
    reads = [line for line in text.splitlines() if line.startswith(timing.READ_MARKER)]
    releases = [line for line in text.splitlines() if line.startswith(RELEASE)]
    activation = [line for line in text.splitlines() if line.startswith(ACTIVATE)]
    require(len(reads) <= 1 and len(activation) == 1
            and re.fullmatch(ACTIVATE + r"prompt_tail_rows=2046 cold_prefix=0 vram_bytes=[1-9]\d*", activation[0]),
            "unexpected reader or DFlash2 activation extent")
    if releases:
        require(plan["arm"] == "release" and releases == [HANDOFF] and len(reads) == 1
                and text.index(reads[0]) < text.index(PREFILL_DONE) < text.index(HANDOFF) < text.index(ACTIVATE),
                "the release did not occur between completed prefill and DFlash2 activation")
    counts = None
    if reads:
        match = timing.READ_COUNTS.fullmatch(reads[0])
        require(match is not None, "malformed mixed-source counters")
        counts = dict(zip(timing.READ_FIELDS, map(int, match.groups()), strict=True))
        require(counts["bytes"] == timing.PREFIX_BYTES and min(counts.values()) > 0,
                "expected resident fragments and direct suffix reads")
    bare = "".join(line for line in text.splitlines(keepends=True)
                   if not line.startswith((timing.READ_MARKER, RELEASE)))
    frame = budget.cache.route(bare, dict(plan, arm="stock"))
    return dict(frame, prefix_reader=counts, released=bool(releases))


def inspect_process(outcome, plan):
    lines = (Path(plan["root"]) / "engine.stderr").read_text().splitlines()
    prepared = [line for line in lines if line.startswith(timing.PREPARE_MARKER)]
    match = re.fullmatch(timing.PREPARE_MARKER + r"requested_mib=20480 prepared=1 prepare_s=(\d+\.\d{3}) detail=",
                         prepared[0]) if len(prepared) == 1 else None
    release = plan["arm"] == "release"
    first, later = outcome["routes"]
    require(match is not None and bool(first["prefix_reader"]) and first["released"] == release
            and bool(later["prefix_reader"]) != release and not later["released"]
            and sum(line.startswith(timing.READ_MARKER) for line in lines) == 2 - int(release)
            and [line for line in lines if line.startswith(RELEASE)] == ([HANDOFF] if release else []),
            "the prepared reader's lifetime or fallback differs")
    outcome["prefix_prepare_s"] = float(match[1])


def decision(processes):
    require(tuple(p["arm"] for p in processes) == ORDER
            and all(p["complete"] and p["passed"] and p["ownership_closed"] and not p["fresh_faults"]
                    and p["native_exit_code"] == 0 and not p["clean_speed"] for p in processes)
            and len({(p["native_identity"]["pid"], p["native_identity"]["start_ticks"]) for p in processes}) == 2,
            "require both independent diagnostic closures")
    retain, release = processes
    matched = retain["routes"][0]["prefix_reader"] == release["routes"][0]["prefix_reader"]
    return dict(handoff_verified=True, later_direct_reader_verified=True, matched_first_reader_work=matched,
                prefix_bytes=timing.PREFIX_BYTES,
                qualified_sustained_speed=False, adopted=False)


def experiment():
    private = timing.load("ple_prefix_handoff_budget", budget.__file__)
    private.ROOT, private.KEY, private.THIS, private.ORDER = ROOT, KEY, THIS, ORDER
    ctx = private.experiment()
    reference = timing.experiment()
    prior_current, prior_pins = ctx.current, ctx.pins
    ctx.selector, ctx.baseline, ctx.request_route = SELECTOR, baseline, request_route
    ctx.extra_sources = (*reference.extra_sources, THIS, build.THIS, build.retained.THIS,
                         build.sustained.THIS)

    def environment(row, plan):
        return dict(reference.environment(row, dict(plan, arm="prefix")),
                    **{SELECTOR: str(int(plan["arm"] == "release"))})

    def pins(revision):
        pinned = prior_pins(revision)
        archived = residence_reference()["sources"]
        # These two controllers later gained the clean timing mode used on V3.
        # The long-request producer and the observed HostSamples path are unchanged.
        v3 = build.sustained.speed_receipt()["sources"]
        comparison = archived | {path: v3[path] for path in (timing.THIS, budget.THIS)}
        require(all(pinned.get(k) == v for k, v in comparison.items()),
                "the frozen diagnostic inputs or V3 controller revisions differ")
        return pinned

    def current(row):
        verified = prior_current(row)
        old = residence_reference()
        old_plan = old["plans"][1]
        expected_env = reference.environment(old, old_plan)
        require(old_plan["arm"] == "prefix" and bank.signature(expected_env) == old_plan["environment_sha256"],
                "recover the original native prefix environment")
        for plan in row["plans"]:
            old_root, new_root = str(timing.ROOT), str(ROOT)
            command = [arg.replace(old_plan["root"], plan["root"]).replace(old_root, new_root)
                       for arg in old_plan["command"]]
            index = command.index("--port") + 1
            command[index] = str(plan["port"])
            env = environment(row, plan)
            require(command == plan["command"] and env.pop(SELECTOR) == str(int(plan["arm"] == "release"))
                    and {k: v.replace(old_plan["root"], plan["root"]) for k, v in expected_env.items()} == env
                    and reference.configuration(old, plan) == ctx.configuration(row, plan),
                    "the original diagnostic envelope differs outside the release selector")
        return verified

    def run(index):
        request = 0

        def watch(identity, plan):
            nonlocal request
            keep = plan["arm"] == "retain"
            observer = HandoffMemory(identity, keep or request == 0, keep)
            request += 1
            return observer

        private.run(ctx, index, watch_memory=watch, validate_process=inspect_process, summarize=decision)

    ctx.environment, ctx.pins, ctx.current, ctx.run = environment, pins, current, run
    ctx.protocol.update(scope="Same rebuilt release engine, two fresh 118785-input requests per process. Both arms "
                              "prepare 20 GiB before readiness. Switch only release before DFlash2 activation.",
                        decision="Require mapped, fully resident, swap-free 20 GiB at the first request begin. "
                                 "Verify the ordered release and missing mapping at both later gates in the release arm. "
                                 "Require identical first mixed-read counts, unchanged native work and ordinary later I/O.",
                        limits="One independent process per arm with host memory sampling. No clean speed, "
                               "physical context, RESTORE or model adoption is inferred from this test.")
    return ctx


if __name__ == "__main__":
    timing.wait.speed.clock.main(experiment())
