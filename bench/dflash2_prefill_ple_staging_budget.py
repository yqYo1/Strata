"""Measure the visited host-memory floor on the retained whole-request model."""

import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_ple_horizon_cache as cache

bank, wait, require = cache.bank, cache.wait, cache.require
grouped = cache.grouped
KEY = "dflash2_prefill_ple_staging_budget_v1"
ROOT = bank.B / KEY.replace("_", "-")
THIS = str(Path(__file__).resolve().relative_to(bank.P))
RUNS = 2
ORDER = ("stock",)
SAMPLE_INTERVAL = 0.5
MAX_SAMPLES = 1802
HOST_RESERVE = 8 << 30
STAGED_BYTES = 7_031_284 * 4096
STAGING_CAPTURE = bank.B / "dflash2-prefill-ple-replay-staging-v1/record.json"
STAGING_SHA = "d123883dd6907683b8826bc943d17d15ce1faf4c57cd105fde656c25e6149080"


def read_kib(path, keys):
    fields = {}
    for line in Path(path).read_text().splitlines():
        name, _, value = line.partition(":")
        if name in keys:
            amount, unit = value.split()
            require(unit == "kB" and name not in fields, "unexpected Linux memory field")
            fields[name] = int(amount) * 1024
    require(fields.keys() == set(keys), "missing Linux memory field")
    return fields


class HostSamples:
    def __init__(self, identity):
        self.identity = identity
        self.samples = []
        self.stopped = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.collect, name="strata-host-memory")

    def sample(self):
        process = Path("/proc", str(self.identity["pid"]))
        proc_stat = (process / "stat").read_text()
        fields = proc_stat[proc_stat.rindex(")") + 2:].split()
        require(int(fields[19]) == self.identity["start_ticks"], "native memory owner changed")
        native = read_kib(process / "status", ("VmRSS", "RssAnon", "RssFile", "VmSwap"))
        total = read_kib("/proc/meminfo", ("MemAvailable", "SwapFree"))
        swap = {}
        for line in Path("/proc/vmstat").read_text().splitlines():
            key, value = line.split()
            if key in ("pswpin", "pswpout"):
                swap[key] = int(value)
        require(swap.keys() == {"pswpin", "pswpout"}, "Linux swap counters unavailable")
        self.samples.append(dict(time_ns=time.monotonic_ns(), **native, **total, **swap))

    def collect(self):
        try:
            while not self.stopped.wait(SAMPLE_INTERVAL):
                require(len(self.samples) < MAX_SAMPLES - 1, "host memory observer exceeded its sample budget")
                self.sample()
        except Exception as error:
            self.error = error

    def start(self):
        self.sample()
        self.thread.start()

    def close(self):
        self.stopped.set()
        if self.thread.ident is not None:
            self.thread.join(3)
            require(not self.thread.is_alive(), "host memory observer did not stop")

    def finish(self):
        self.close()
        require(self.error is None, f"host memory sample failed: {self.error}")
        self.sample()
        first, last = self.samples[0], self.samples[-1]
        minimum = min(self.samples, key=lambda sample: sample["MemAvailable"])
        require(len(self.samples) >= 2 and last["time_ns"] > first["time_ns"], "empty host memory interval")
        swap = {key: last[key] - first[key] for key in ("pswpin", "pswpout")}
        require(min(swap.values()) >= 0, "Linux swap counter went backwards")
        return dict(samples=len(self.samples), start_available=first["MemAvailable"],
                    end_available=last["MemAvailable"], min_available=minimum["MemAvailable"],
                    min_available_offset_ns=minimum["time_ns"] - first["time_ns"],
                    min_swap_free=min(sample["SwapFree"] for sample in self.samples),
                    maxima={key: max(sample[key] for sample in self.samples)
                            for key in ("VmRSS", "RssAnon", "RssFile", "VmSwap")},
                    swap_pages=swap)


def decision(processes):
    (run,) = processes
    windows = run["host_memory"]
    require(run["passed"] and run["complete"] and run["ownership_closed"] and not run["fresh_faults"]
            and len(windows) == RUNS, "need a complete diagnosed model process")
    floor = min(window["min_available"] for window in windows)
    return dict(visited_min_available=floor, staged_image_bytes=STAGED_BYTES, host_reserve=HOST_RESERVE,
                margin_after_image_and_reserve=floor - STAGED_BYTES - HOST_RESERVE,
                enough_sampled_headroom=floor >= STAGED_BYTES + HOST_RESERVE,
                real_co_residency_tested=False)


def run(ctx, index, *, watch_memory=None, validate_process=None, summarize=decision,
        collect_host_memory=True):
    row = bank.previous.read(ctx.ROOT / "record.json")
    basis = wait.basis
    original_runner = basis.core.source.device.load_module("ple_host_memory", basis.comparison.__file__)
    original_models = original_runner.shared.models
    original_runner.shared = SimpleNamespace(**vars(original_runner.shared))
    original_runner.fingerprint = bank.signature
    samples = None

    def model_pins(config, assets, full=False):
        original_models.model_pins(row["configuration"], assets, full=full)
        for flag in ("--draft-model", "--mtp-draft-vocab"):
            source = config["args"][config["args"].index(flag) + 1]
            require(bank.sha(source) == row["dflash2_assets"][source], "DFlash2 asset changed")

    def validate_model(text, _):
        require(text.count("strata native head DPAS: ready=1 columns=4 layout=canonical") == 1
                and not re.search(r"(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:", text),
                "unexpected model route or observer")

    def gate(outcome, request, edge, _):
        nonlocal samples
        windows = outcome.setdefault("host_memory", [])
        require(request == len(windows), "memory request order changed")
        if edge == "begin":
            require(samples is None, "overlapping host memory windows")
            identity = outcome["native_identity"]
            samples = HostSamples(identity) if watch_memory is None else watch_memory(identity, row["plans"][index])
            samples.start()
        else:
            require(samples is not None, "missing host memory begin gate")
            windows.append(samples.finish())
            samples = None

    def after_execution(outcome, row, plan):
        require(outcome["request_routes_checked_before_continue"] == RUNS
                and [[route["request_work"], route["bank_upload_bytes"]] for route in outcome["routes"]]
                    == row["constant_request_work"],
                "actual request work or model route changed")
        cache.phase.check_first_cache((Path(plan["root"]) / "engine.stderr").read_text(), "stock", RUNS)
        outcome.update(arm=plan["arm"], clean_speed=outcome["clean_speed"] and not collect_host_memory)
        if validate_process is not None:
            validate_process(outcome, plan)

    def launch_clock(outcome, edge, _):
        if edge == "begin":
            outcome["benchmark_launch_monotonic_ns"] = time.monotonic_ns()

    original_runner.shared.models = SimpleNamespace(model_pins=model_pins)
    policy = SimpleNamespace(ROOT=ctx.ROOT, ORDER=[(wait.READ, wait.speed.HEADS)] * len(ctx.ORDER), RUNS=RUNS,
        current=ctx.current, native_context=lambda data, _: data, environment=ctx.environment, save=ctx.save,
        request_route=ctx.request_route, after_execution=after_execution,
        decision=summarize, validate_model_text=validate_model)
    if collect_host_memory:
        policy.observe_gate = gate
    else:
        policy.observe_lifetime = launch_clock
    try:
        original_runner.run(index, policy)
    finally:
        if samples is not None:
            samples.close()


def experiment():
    isolated = wait.basis.core.source.device.load_module("ple_budget_campaign", cache.__file__)
    isolated.ROOT, isolated.KEY = ROOT, KEY
    ctx = isolated.experiment()
    baseline, command = ctx.baseline, ctx.command
    ctx.THIS, ctx.ORDER = THIS, ORDER
    ctx.extra_sources = (*ctx.extra_sources, cache.THIS, THIS)

    def budget_baseline():
        selected = baseline()
        require(bank.sha(STAGING_CAPTURE) == STAGING_SHA, "the prepared PLE evidence changed")
        selected["request_hashes"] = {str(wait.READ): selected["request_hashes"][str(wait.READ)][:RUNS]}
        selected["constant_request_work"] = selected["constant_request_work"][:RUNS]
        return dict(selected, staging_replay_sha256=STAGING_SHA)

    def budget_command(plan):
        argv = command(plan)
        argv[argv.index("--runs") + 1] = str(RUNS)
        return argv

    ctx.baseline, ctx.command = budget_baseline, budget_command
    ctx.run = lambda index: run(ctx, index)
    ctx.protocol.update(order=list(ORDER), requests_per_process=RUNS, dedicated_cache_rows=0,
        added_cache_array_bytes=0,
        scope="Sample the stock model with the full long-prefill record horizon at the request gates.",
        decision="Compare the sampled MemAvailable floor to the anonymous image plus the existing 8 GiB reserve.",
        limits="Sampled Linux host capacity and swap activity. A positive arithmetic margin still needs "
               "actual co-residency, physical extent, RESTORE and independent decode validation.")
    return ctx


if __name__ == "__main__":
    wait.speed.clock.main(experiment())
