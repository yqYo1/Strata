"""Qualify resident-prefix admission and actual whole-request PLE execution."""

import fcntl
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_build as build
import dflash2_prefill_ple_staging_budget as budget
import dflash2_primary_checks as fixtures

bank, wait, require = budget.bank, budget.wait, budget.require
load = wait.basis.core.source.device.load_module
THIS = "bench/dflash2_prefill_ple_prefix_check.py"
KEY = "dflash2_prefill_ple_prefix_residency_v1"
ROOT = bank.B / KEY.replace("_", "-")
TRACE_KEY = "dflash2_prefill_ple_prefix_trace_v1"
TRACE_ROOT = bank.B / TRACE_KEY.replace("_", "-")
STOCK = budget.ROOT / "record.json"
STOCK_SHA = "dd0bb5cc4477d291b99d4b77a02bc853ca6de1a43e382c5b183193fa8bec9899"
PREFIX_BYTES = 20 << 30
ORDER = ("direct", "prefix")
SELECTOR = "STRATA_SYCL_PREFILL_PLE_PREFIX_MIB"
READ_MARKER = "strata prefill PLE prefix read: "
PREPARE_MARKER = "strata serve: prefill PLE prefix "
HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) (\S+) (\S+) (\d+)\s*(.*)$")
READ_FIELDS = ("bytes", "resident_reads", "resident_row_bytes", "direct_reads", "direct_bytes")
READ_COUNTS = re.compile(READ_MARKER + " ".join(fr"{name}=(\d+)" for name in READ_FIELDS))
MEM_FIELDS = ("Size:", "Rss:", "Swap:")


def stock_reference():
    require(bank.sha(STOCK) == STOCK_SHA, "the sealed host-memory reference changed")
    stock = bank.previous.read(STOCK)
    reference = bank.previous.historic("52de1aa34", budget.KEY)
    require(wait.retained.closed(stock, "closed") and stock["decision"] == reference["decision"]
            and stock["request_hashes"] == reference["request_hashes"]
            and stock["native_source_commit"] == build.STOCK, "recover the sealed stock request and RAM evidence")
    return stock


def native_build():
    native = bank.previous.read(build.ROOT / "record.json")
    require(wait.retained.closed(native, "built"), "require the completed coherent candidate build")
    build.context().check(native)
    require(native["native_source_commit"] == build.CANDIDATE, "unexpected native source")
    return native


def traced_fixture(action):
    check = load("prefix_traced_fixture", fixtures.__file__)
    check.KEY, check.ROOT, check.THIS, check.ORDER = TRACE_KEY, TRACE_ROOT, THIS, ("taps",)

    def built():
        return native_build(), stock_reference()["native_validation_probe"]

    check.build = built
    if action == "trace-prepare":
        check.prepare()
    else:
        row = bank.previous.read(TRACE_ROOT / "record.json")
        original = bank.P / fixtures.THIS
        require(original.read_bytes() == wait.basis.validation.git(
            "show", f"{row['controller_commit']}:{fixtures.THIS}"), "the inherited traced fixture controller changed")
        check.execute("taps")


def read_prefix_smaps(identity, required):
    process = Path("/proc", str(identity["pid"]))
    stats = []
    active = None
    with (process / "smaps").open() as stream:
        for line in stream:
            header = HEADER.fullmatch(line.rstrip("\n"))
            if header:
                start, end, mode, offset, device, inode, name = header.groups()
                size = int(end, 16) - int(start, 16)
                active = {} if (size == PREFIX_BYTES and mode == "r--p" and int(offset, 16) == 0
                                and device == "00:00" and inode == "0" and not name) else None
                if active is not None:
                    stats.append(active)
            elif active is not None:
                fields = line.split()
                if fields and fields[0] in MEM_FIELDS:
                    name, amount, unit = fields
                    require(unit == "kB" and name not in active, "unexpected prefix residency field")
                    active[name] = int(amount) * 1024
    require(len(stats) == int(required), "expected one exact read-only anonymous prefix only in the enabled arm")
    if not required:
        return None
    fields = stats[0]
    require(fields == dict(zip(MEM_FIELDS, (PREFIX_BYTES, PREFIX_BYTES, 0), strict=True)),
            "the native prefix is not fully resident and swap-free")
    return dict(size_bytes=fields["Size:"], rss_bytes=fields["Rss:"], swap_bytes=fields["Swap:"])


class PrefixMemory(budget.HostSamples):
    def __init__(self, identity, plan):
        super().__init__(identity)
        self.required = plan["arm"] == "prefix"

    def start(self):
        self.at_start = read_prefix_smaps(self.identity, self.required)
        super().start()

    def finish(self):
        result = super().finish()
        result.update(prefix_start=self.at_start, prefix_end=read_prefix_smaps(self.identity, self.required))
        require(result["maxima"]["VmSwap"] == 0 and result["min_available"] >= budget.HOST_RESERVE,
                "native swapping or the sampled physical RAM floor failed")
        return result


def inspect_process(outcome, plan):
    text = (Path(plan["root"]) / "engine.stderr").read_text()
    markers = [line for line in text.splitlines() if line.startswith(PREPARE_MARKER)]
    expect = plan["arm"] == "prefix"
    require("strata prefill PLE prefix released:" not in text and len(markers) == int(expect),
            "unexpected startup preparation or memory-pressure release")
    outcome["prefix_prepare_s"] = None
    if expect:
        match = re.fullmatch(PREPARE_MARKER + r"requested_mib=20480 prepared=1 prepare_s=(\d+\.\d{3}) detail=", markers[0])
        require(match is not None, "native prefix was not prepared at readiness")
        outcome["prefix_prepare_s"] = float(match[1])


def decision(processes):
    direct, prefix = processes
    require(tuple(run["arm"] for run in processes) == ORDER and all(
        run["complete"] and run["passed"] and run["ownership_closed"] and not run["fresh_faults"]
        and not run["clean_speed"] for run in processes), "require both closed diagnostic arms")
    return dict(co_residency_passed=True, clean_speed=False, prefix_bytes=PREFIX_BYTES,
                requires_clean_matched_timing=True,
                sampled_min_ram=[min(w["min_available"] for w in r["host_memory"]) for r in processes],
                paired_prompt_time_ratios=[a["prompt_ms"] / b["prompt_ms"]
                    for a, b in zip(prefix["samples"], direct["samples"], strict=True)])


def experiment():
    private = load("prefix_residency_campaign", budget.__file__)
    private.ROOT, private.KEY, private.THIS, private.ORDER = ROOT, KEY, THIS, ORDER
    ctx = private.experiment()
    baseline, environment, route, current = ctx.baseline, ctx.environment, ctx.request_route, ctx.current
    ctx.extra_sources = (*ctx.extra_sources, budget.THIS, build.THIS, fixtures.THIS)
    ctx.selector = SELECTOR

    def model_baseline():
        row, stock, native = baseline(), stock_reference(), native_build()
        require(all(row[k] == stock[k] for k in (
            "binary", "request_hashes", "constant_request_work", "driver", "boot", "native_validation_probe")),
            "keep the verified stock workload, work and runtime")
        traced = bank.previous.read(TRACE_ROOT / "record.json")
        require(traced["complete"] and traced["passed"] and traced["ownership_closed"] and not traced["active"]
                and traced["build_sha256"] == bank.signature(build.builder.compact(native))
                and traced["plans"][0]["commands"][0]["binary"] == native["binaries"]["sycl_dflash2_test"],
                "require the same-build small traced fixture")
        result = build.grouped.validate.committed(bank.RESULT, (TRACE_KEY,))
        require(result == {k: v for k, v in traced.items() if k != "environment"},
                "commit the exact traced result before model execution")
        return dict(row, binary=native["binaries"]["strata"], native_source_commit=native["native_source_commit"],
                    native_build_sha256=traced["build_sha256"], trace_result_sha256=bank.signature(result))

    def model_environment(row, plan):
        return dict(environment(row, plan), **{SELECTOR: "20480" if plan["arm"] == "prefix" else "0"})

    def model_current(row):
        verified = current(row)
        settings = []
        require(tuple(plan["arm"] for plan in row["plans"]) == ORDER, "unexpected diagnostic arm order")
        for plan in row["plans"]:
            case_root = plan["root"]
            env = model_environment(row, plan)
            require(env.pop(SELECTOR) == ("20480" if plan["arm"] == "prefix" else "0"),
                    "unexpected native prefix selector")
            argv = [value.replace(case_root, "<case>") for value in plan["command"]]
            argv[argv.index("--port") + 1] = "<port>"
            settings.append((
                {k: v.replace(case_root, "<case>") for k, v in env.items()},
                argv,
                json.dumps(json.loads((Path(case_root) / "config.json").read_text()), sort_keys=True)
                .replace(case_root, "<case>"),
            ))
        require(settings[0] == settings[1], "another command, config or environment setting differs")
        return verified

    def model_route(text, plan):
        markers = [line for line in text.splitlines() if line.startswith(READ_MARKER)]
        expect = plan["arm"] == "prefix"
        require(len(markers) == int(expect), "a long request did not use its assigned reader")
        bare = "".join(line for line in text.splitlines(keepends=True) if not line.startswith(READ_MARKER))
        frame = route(bare, dict(plan, arm="stock"))
        if expect:
            match = READ_COUNTS.fullmatch(markers[0])
            require(match is not None, "malformed mixed-source counters")
            counts = dict(zip(READ_FIELDS, map(int, match.groups()), strict=True))
            require(counts["bytes"] == PREFIX_BYTES and all(counts[k] > 0 for k in READ_FIELDS),
                    "expected both resident fragments and exact native direct suffix reads")
            frame["prefix_reader"] = counts
        return frame

    ctx.baseline, ctx.environment, ctx.request_route = model_baseline, model_environment, model_route
    ctx.current = model_current
    ctx.run = lambda index: private.run(ctx, index, watch_memory=PrefixMemory,
                                      validate_process=inspect_process, summarize=decision)
    ctx.protocol.update(scope="Same native executable and two frozen technical-prose inputs. "
                              "Toggle the 20 GiB PLE prefix only. Measure readiness preparation and residency.",
                        decision="Require the exact observed mode-16 route and work, complete mixed-source spans, "
                                 "fully resident un-swapped pages at both gates and no new Xe fault.",
                        limits="Host-memory and mapping observations, one independent process per arm. "
                               "Performance, physical context, RESTORE and sustained decode remain separate.")
    return ctx


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    if action in ("trace-prepare", "trace"):
        with (bank.B / "owned-v0141-measurement.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bank.builder.guards.no_model_owners([])
            traced_fixture(action)
    else:
        wait.speed.clock.main(experiment())
