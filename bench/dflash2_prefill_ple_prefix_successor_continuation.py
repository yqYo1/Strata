"""Measure sustained DFlash2 decode after each verified V3 PLE route."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_successor_speed as speed
import dflash2_primary_continuation as primary

bank, basis, require = speed.bank, primary.basis, speed.require
timing, split = speed.timing, primary.continuation
grouped = timing.budget.grouped
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_prefill_ple_prefix_continuation_v3"
ROOT = bank.B / KEY.replace("_", "-")
SPEED_SHA = "1c4c603b2c737f6024d4ff6cb62f1268fd6a0d5613acb4e22d4d8f11a0ed4b84"
ORDER = timing.SPEED_ORDER
WORKLOAD = "regular-code"
PREFILL_WORK = ("residual_gpu_rows", "direct_pieces", "kv", "bank_h2d_requested_bytes",
                "placement_preserved", "ple_record_window_chunks")
PLAN = dict(order=list(ORDER), input_case=split.INPUT_CASE, workload=WORKLOAD,
    scope="Use the physical-context, RESTORE and clean timing V3 engine in three pairs. Toggle only the "
          "20 GiB prefix. Use the maintained thinking-enabled split code body and its count-only preflight.",
    route="Verify the same native arguments, stock decode, mode-16 prefill, whole-request reader, "
          "and actual mixed read only in the prefix arm. Keep the original short warmups.",
    decision="Require at least 1024 generated tokens and a visible answer. Check the strong band "
             "(at least 60% acceptance) in every eligible sample. Require equal request and native work "
             "and repeated clean closures. Require a paired prefix/direct decode-rate geometric mean of at least one.",
    limits="One sustained workload. Weak-acceptance classification, agent sessions and adoption remain separate.",
    stop=primary.PLAN["stop"])


def speed_receipt():
    path = speed.ROOT / "record.json"
    require(bank.sha(path) == SPEED_SHA, "the sealed V3 prefill comparison changed")
    return bank.previous.read(path)


def baseline():
    selected = speed.baseline()
    tested = speed_receipt()
    compact = speed.experiment().compact(tested)
    require(timing.wait.retained.closed(tested, "closed")
            and compact == basis.validation.committed(bank.RESULT, (speed.KEY,))
            and tested["decision"] == timing.clean_decision(tested["processes"])
            and tested["decision"]["repeated_first_gain"] and tested["decision"]["subsequent_preserved"]
            and all(tested[k] == v for k, v in selected.items()),
            "finish the exact sustained-route predecessor with both timing gates")
    return dict(selected, native_context_qualified=True, v3_clean_timing_sha256=SPEED_SHA)


def command(plan):
    return [*split.command(plan), "--long-generation-workload", WORKLOAD]


def read_suite(root, workload_id):
    result = split.read_complete_suite(root, workload_id, workloads=(WORKLOAD,))
    path, = (root / "bench").glob("*/results.json")
    sampling = bank.previous.read(path)["results"]["long_generation"]["sampling"]
    expected = split.suite.official.d.client.long_generation.sampling_plan("greedy")
    require(sampling == expected, "the fixed code workload no longer uses greedy decoding")
    return result


def routes(log, samples, arm):
    checked = primary.routes(log, samples, "dflash2", workloads=(WORKLOAD,))
    prefix = arm == "prefix"
    preparations = [line for line in log.splitlines() if line.startswith(timing.PREPARE_MARKER)]
    require(len(preparations) == int(prefix) and not any(marker in log for marker in (
        "strata prefill PLE prefix released:", grouped.phase.START, grouped.phase.TICKET,
        grouped.PRODUCER, grouped.CONSUMER, grouped.geometry.timing.MARKER,
        *grouped.geometry.OBSERVED_PREFIXES)), "unexpected PLE preparation, cache or observer")
    if prefix:
        prepared = re.fullmatch(timing.PREPARE_MARKER +
                                r"requested_mib=20480 prepared=1 prepare_s=(\d+\.\d{3}) detail=", preparations[0])
        require(prepared, "the prepared prefix is missing at startup")
        checked[WORKLOAD]["prefix_prepare_s"] = float(prepared[1])

    start = 0
    for header, sample in zip(re.finditer(primary.footer.HEADER, log, re.M), samples, strict=True):
        frame, start = log[start:header.start()], header.end()
        windows = [line for line in frame.splitlines() if line.startswith(grouped.MARKER)]
        reads = [line for line in frame.splitlines() if line.startswith(timing.READ_MARKER)]
        if sample.get("workload") != WORKLOAD:
            require(not windows and not reads, "a warmup used a long-prefill reader")
            continue
        chunk = primary.speed.CHUNK
        depth = (sample["read_tokens"] - 2) // chunk + 1
        require(windows == [f"{grouped.MARKER}tokens_per_chunk={chunk} window_chunks={depth}"]
                and len(reads) == int(prefix), "the sustained request did not use its assigned PLE reader")
        checked[WORKLOAD]["ple_record_window_chunks"] = depth
        if prefix:
            match = timing.READ_COUNTS.fullmatch(reads[0])
            require(match is not None, "malformed mixed-source counters")
            counts = dict(zip(timing.READ_FIELDS, map(int, match.groups()), strict=True))
            require(counts["bytes"] == timing.PREFIX_BYTES and all(counts[k] > 0 for k in timing.READ_FIELDS),
                    "expected resident fragments and direct suffix reads")
            checked[WORKLOAD]["prefix_reader"] = counts
    require(all(marker not in log[start:] for marker in (grouped.MARKER, timing.READ_MARKER)),
            "unchecked PLE work after the final request")
    return checked


def decision(processes):
    require(tuple(p["arm"] for p in processes) == ORDER
            and all(p["passed"] and p["complete"] and p["ownership_closed"]
                    and p["native_exit_code"] == 0 and not p["fresh_faults"] for p in processes)
            and len({(p["native_identity"]["pid"], p["native_identity"]["start_ticks"]) for p in processes}) == len(ORDER),
            "six independent complete code processes required")
    pairs, acceptance = [], []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        direct, prefix = sorted((left, right), key=lambda p: p["arm"])
        a, b = [next(s for s in p["evidence"]["samples"] if s.get("workload") == WORKLOAD)
                for p in (direct, prefix)]
        ra, rb = (p["routes"][WORKLOAD] for p in (direct, prefix))
        acceptance.extend(s["drafts_accepted"] / s["drafts_offered"] for s in (a, b))
        tg = [p["evidence"]["decode_rates"][WORKLOAD] for p in (direct, prefix)]
        pairs.append(dict(tg=tg, tg_ratio=tg[1] / tg[0],
                          prefill_time_ratio=b["prompt_ms"] / a["prompt_ms"], ttft_ratio=b["ttft_s"] / a["ttft_s"],
                          matched_work=all(a[k] == b[k] for k in ("request_sha256", *split.WORK_FIELDS))
                          and all(ra[k] == rb[k] for k in (*PREFILL_WORK, "expert_work")),
                          same_output=all(a[k] == b[k] for k in ("output_sha256", "reasoning_sha256"))))
    tg_ratio = statistics.geometric_mean(pair["tg_ratio"] for pair in pairs)
    strong = min(acceptance) >= .60
    return dict(pairs=pairs, strong_case_confirmed=strong, accepted_fraction_direct_then_prefix=acceptance,
                tg_geomean_ratio=tg_ratio,
                decode_preserved=strong and all(pair["matched_work"] for pair in pairs) and tg_ratio >= 1,
                sustained_70_prefix_all_samples=all(pair["tg"][1] >= 70 for pair in pairs), adopted=False)


def experiment():
    ctx = primary.experiment()
    measured = speed.experiment()
    old_pins, old_current = ctx.pins, ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.command, ctx.routes, ctx.protocol = baseline, command, routes, PLAN
    ctx.environment = measured.environment
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision

    def pins(revision):
        values = old_pins(revision) | measured.pins(revision)
        path = bank.P / THIS
        require(path.read_bytes() == basis.validation.git("show", f"{revision}:{THIS}"),
                "commit the exact sustained controller")
        values[THIS] = bank.sha(path)
        return values

    def current(row):
        verified = old_current(row)
        original = speed_receipt()
        for old, new in zip(original["plans"], row["plans"], strict=True):
            previous = ctx.environment(original, old)
            relocated = {k: v.replace(old["root"], new["root"]) for k, v in previous.items()}
            require(old["arm"] == new["arm"] and bank.signature(previous) == old["environment_sha256"]
                    and relocated == ctx.environment(row, new)
                    and measured.configuration(original, dict(old, root=new["root"])) == ctx.configuration(row, new),
                    "the sustained launch changed a native timing setting")
        return verified

    ctx.pins, ctx.current = pins, current
    return ctx


if __name__ == "__main__":
    primary.clock.main(experiment())
