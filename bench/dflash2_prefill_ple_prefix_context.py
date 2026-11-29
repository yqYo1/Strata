"""Check the same physical context with direct and RAM-prefix PLE."""

import fcntl
from pathlib import Path
import re
import select
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_context_build as successor
import dflash2_primary_context as physical

timing, bank, require = successor.timing, successor.bank, successor.require
basis = physical.basis
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_prefill_ple_prefix_physical_v2"
ROOT = bank.B / KEY.replace("_", "-")
PREVIOUS_KEY = "dflash2_prefill_ple_prefix_physical_v1"
PREVIOUS_ROOT = bank.B / PREVIOUS_KEY.replace("_", "-")
PREVIOUS_COMMIT = "43acd6224c52f415352f4048fa382eb19590e942"
PREVIOUS_SHA = "fb3403f15c990f4c5f49569515d18fa1846fedf9966d668ba8ba014dff8ea786"
TRACE_KEY = "dflash2_prefill_ple_prefix_physical_trace_v1"
TRACE_ROOT = bank.B / TRACE_KEY.replace("_", "-")
ORDER = ("short-copy", "full-copy", "full-prefix")
PLAN = dict(
    order=["host", *ORDER],
    scope="Reuse the three already verified controls. Repeat the enabled arm on the same successor build.",
    gates="Check bounded host controls, both exact physical routes, full per-layer KV coverage and the final "
          "262144th input slot with zero output. Verify the RAM prefix is prepared, then retained or released "
          "at mode-2 prefill entry. Only the prefix selector differs between the full cases.",
    stop=physical.PLAN["stop"],
    limits="Physical context and a single memory boundary. Live RESTORE, server timing and sustained decode "
           "are separate checks.",
)
PREPARED = "strata generate: prefill PLE prefix "
RELEASED = "strata prefill PLE prefix released: reason=prefill_host_headroom"
MODE2_ENTRY = b"strata prefill: layer-major candidate, tokens=262143 "


def native_build():
    row = bank.previous.read(successor.ROOT / "record.json")
    require(timing.wait.retained.closed(row, "built"), "require the coherent successor build")
    successor.context().check(row)
    return row


def inspect_mapping(io, entry, stderr, identity):
    io.proc.stdin.close()
    snapshot = None
    text = bytearray()
    with stderr.open("rb") as stream:
        while not io.exit_watch.poll(0) or not io.eof:
            io.poll()
            if snapshot is None:
                text.extend(stream.read())
                if MODE2_ENTRY in text:
                    saved = entry["direct_identity"]
                    now = identity(saved["pid"])
                    require(now and now["state"] != "Z"
                            and now["start_ticks"] == saved["start_ticks"] and now["sid"] == saved["pid"],
                            "physical-context owner changed")
                    released = RELEASED.encode() in text
                    require(PREPARED.encode() in text, "missing standalone RAM preparation")
                    snapshot = dict(released=released,
                                    mapping=timing.read_prefix_smaps(saved, not released))
                    entry["prefix_at_mode2_entry"] = snapshot
            if select.select([io.proc.stdout], [], [], 0.10)[0]:
                io.read()
                io.pending.clear()
    require(snapshot is not None, "missing live mode-2 memory boundary")
    return snapshot


def experiment():
    ctx = physical.experiment()
    ctx.ROOT, ctx.KEY, ctx.ORDER = ROOT, KEY, ORDER
    original_environment, original_evidence = ctx.environment, ctx.evidence
    mapping = None
    original_owner = ctx.owner_module

    class Owner(original_owner.Owner):
        def run(self, label, argv, env, cwd, **limits):
            nonlocal mapping
            if label == "full-prefix":
                def observe(io, entry):
                    nonlocal mapping
                    mapping = inspect_mapping(io, entry, self.output / (label + ".stderr"), original_owner.identity)
                limits["interaction"] = observe
            return super().run(label, argv, env, cwd, **limits)

    def environment(row, case):
        return dict(original_environment(row, case), STRATA_SYCL_PREFILL_PLE_EARLY_READ="1",
                    STRATA_SYCL_PREFILL_PLE_RECORD_WINDOW="all",
                    **{timing.SELECTOR: "20480" if case["name"] == "full-prefix" else "0"})

    def inputs(revision):
        native = native_build()
        trace_row = bank.previous.read(TRACE_ROOT / "record.json")
        traced = basis.validation.committed(bank.RESULT, (TRACE_KEY,))
        require(traced == {k: v for k, v in trace_row.items() if k != "environment"}
                and trace_row["stage"] == "taps_passed" and trace_row["complete"] and trace_row["passed"]
                and trace_row["ownership_closed"] and not trace_row["active"]
                and trace_row["build_sha256"] == bank.signature(successor.builder.compact(native))
                and trace_row["plans"][0]["commands"][0]["binary"] == native["binaries"]["sycl_dflash2_test"],
                "require the closed same-build traced DFlash2 check")
        prior, seed = physical.reference()
        measured = bank.previous.read(timing.SPEED_ROOT / "record.json")
        require(bank.sha(timing.SPEED_ROOT / "record.json") == successor.TIMING_SHA
                and all(seed[k] == measured[k] for k in (
                    "boot", "driver", "runtime_manifest", "native_validation_probe", "model_assets", "dflash2_assets")),
                "the standalone fixture must use the timed model and runtime")
        require(seed["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                and all(bank.sha(path) == digest for path, digest in seed["dflash2_assets"].items()),
                "the standalone runtime boot or DFlash2 assets changed")
        basis.comparison.shared.models.model_pins(seed["configuration"], seed["model_assets"], full=False)
        profile = bank.previous.historic(physical.checks.primary.PREFILL, "dflash2_snapshot_direct_prefill_v1")[
            "ranking_profile"]
        path = bank.P / "data/expert-profile.bin"
        args = list(seed["draft_arguments"])
        index = args.index("--expert-profile") + 1
        require(args[index] == profile["path"] and bank.sha(path) == profile["sha256"],
                "preserve the standalone expert ranking")
        args[index] = str(path)
        pins = ctx.source_pins(revision)
        for name in (THIS, successor.THIS, physical.THIS, physical.upload.THIS, timing.THIS,
                     timing.fixtures.THIS, str(path.relative_to(bank.P))):
            require((bank.P / name).read_bytes() == basis.validation.git("show", f"{revision}:{name}"),
                    "commit each exact standalone input")
            pins[name] = bank.sha(bank.P / name)
        keys = ("configuration", "environment_template", "model_assets", "native_validation_probe",
                "driver", "boot", "runtime_manifest", "dflash2_assets", "vocab_size")
        row = {k: seed[k] for k in keys}
        row.update(native_source_commit=native["native_source_commit"],
                   native_build_sha256=traced["build_sha256"], binary=native["binaries"]["strata_full_context_diagnostic"],
                   host_binary=native["binaries"]["full_context_diagnostic_host_test"],
                   source_commit=revision, sources=pins, budgets=ctx.BUDGET, plan=PLAN,
                   prior_evidence=physical.REFERENCE, trace_sha256=bank.signature(traced), draft_arguments=args,
                   ranking_paths=dict(reference=profile["path"], current=str(path)))
        return row, prior

    def cases(row, prior):
        launch = dict(row, configuration=dict(row["configuration"], args=row["draft_arguments"]))
        result = []
        for name in ORDER:
            old = prior["cases"][int(name != "short-copy")]
            case = ctx.make_case(launch, name)
            path = Path(case["fixture"]["path"])
            relocated = {old["fixture"]["path"]: str(path),
                         row["ranking_paths"]["reference"]: row["ranking_paths"]["current"]}
            require(case["fixture"]["sha256"] == old["fixture"]["sha256"]
                    and path.read_bytes() == ctx.token_bytes(case["tokens"])
                    and case["command"][1:] == [relocated.get(arg, arg) for arg in old["command"][1:]]
                    and bank.signature(original_environment(row, dict(case, root=old["root"]))) ==
                        old["environment_sha256"], "standalone fixture or original launch changed")
            result.append(case)
        comparable = [{k: v.replace(case["root"], "<case>") for k, v in environment(row, case).items()
                       if k != timing.SELECTOR} for case in result[1:]]
        require(comparable[0] == comparable[1], "another full-context setting changed")
        return result

    def controls(row):
        receipt = PREVIOUS_ROOT / "record.json"
        require(bank.sha(receipt) == PREVIOUS_SHA, "the original failed campaign changed")
        previous = bank.previous.read(receipt)
        archived = bank.previous.historic(PREVIOUS_COMMIT, PREVIOUS_KEY)
        require(basis.compact(previous) == archived
                and previous["stage"] == "failed" and previous["ownership_closed"] and not previous["active"]
                and previous["outcomes"]["full-prefix"]["error"] == "KeyError('full-prefix')"
                and previous["outcomes"]["full-prefix"]["native_exit_code"] == 0,
                "require the original closed lookup failure")
        require(all(previous[k] == row[k] for k in (
            "configuration", "environment_template", "model_assets", "native_validation_probe", "driver", "boot",
            "runtime_manifest", "dflash2_assets", "vocab_size", "native_source_commit", "native_build_sha256",
            "binary", "host_binary", "budgets", "trace_sha256", "draft_arguments", "prior_evidence", "ranking_paths")),
            "the already measured control inputs differ")
        for old, new in zip(previous["cases"], row["cases"], strict=True):
            original = environment(previous, old)
            current = environment(row, new)
            require(all(old[k] == new[k] for k in ("name", "full", "direct", "tokens", "outputs", "wall"))
                    and old["fixture"]["sha256"] == new["fixture"]["sha256"]
                    and [arg.replace(str(PREVIOUS_ROOT), str(ROOT)) for arg in old["command"]] == new["command"]
                    and bank.signature(original) == old["environment_sha256"]
                    and bank.signature(current) == new["environment_sha256"]
                    and {k: v.replace(str(PREVIOUS_ROOT), str(ROOT)) for k, v in original.items()} == current,
                    "the successor changed a frozen physical case")
        accepted = {name: previous["outcomes"][name] for name in ("host", "short-copy", "full-copy")}
        require(all(outcome["complete"] and outcome["passed"] and outcome["ownership_closed"]
                    and not outcome["fresh_faults"] for outcome in accepted.values())
                and accepted["full-copy"]["final_slot_consumed"], "require the three verified controls")
        return accepted

    def evidence(stdout, stderr, row, case, pid):
        enabled = case["name"] == "full-prefix"
        reference_case = dict(case, name="full-copy") if enabled else case
        result = original_evidence(stdout, stderr, row, reference_case, pid)
        markers = [line for line in stderr.splitlines() if line.startswith(PREPARED)]
        require(result["same_fixture_output_ids"] and timing.READ_MARKER not in stderr
                and timing.budget.grouped.MARKER not in stderr
                and len(markers) == int(enabled) and (enabled or RELEASED not in stderr),
                "the standalone outputs or PLE fallback changed")
        if enabled:
            prepared = re.fullmatch(PREPARED + r"requested_mib=20480 prepared=1 prepare_s=(\d+\.\d{3}) detail=",
                                    markers[0])
            require(prepared and mapping is not None and stderr.count(RELEASED) == int(mapping["released"]),
                    "require actual prefix preparation and its single live mode-2 boundary")
            control = row["outcomes"]["full-copy"]
            require(all(result[k] == control[k] for k in (
                "window", "gpu_rows", "host_rows", "batched_rows", "kv_stage", "generated_ids",
                "output_ids_sha256", "final_slot_consumed")), "the enabled full-context case changed native work")
            result.update(prefix_prepare_s=float(prepared[1]), prefix_at_mode2_entry=mapping)
        return result

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT),
                "inspect any previous physical-context attempt")
        row, prior = inputs(basis.validation.git("rev-parse", "HEAD").decode().strip())
        ROOT.mkdir(mode=0o700)
        (ROOT / "host").mkdir(mode=0o700)
        for size, length in (("short", 16385), ("full", ctx.CAPACITY)):
            (ROOT / ("tokens-" + size + ".txt")).write_bytes(ctx.token_bytes(length))
        row["cases"] = cases(row, prior)
        for case in row["cases"]:
            for directory in ("tmp", "cache"):
                (Path(case["root"]) / directory).mkdir(mode=0o700, parents=True)
        row.update(stage="running", outcomes=controls(row), previous_result_sha256=PREVIOUS_SHA,
                   complete=False, passed=False, active=False, ownership_closed=True)
        ctx.save(row)

    def current(row):
        require(basis.validation.committed(bank.RESULT, (KEY,)) == basis.compact(row),
                "commit the preceding physical-context stage")
        expected, prior = inputs(row["source_commit"])
        require(all(row[k] == v for k, v in expected.items()) and row["cases"] == cases(row, prior),
                "the frozen physical-context plan changed")
        require(row["previous_result_sha256"] == PREVIOUS_SHA
                and {name: row["outcomes"][name] for name in ("host", "short-copy", "full-copy")} == controls(row),
                "the original verified controls changed")

    ctx.owner_module = SimpleNamespace(**(vars(original_owner) | {"Owner": Owner}))
    ctx.environment, ctx.evidence, ctx.prepare, ctx.current = environment, evidence, prepare, current
    return ctx


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ("prepare", "full-prefix"),
            "select one full-context repair stage with the pinned interpreter")
    with (bank.B / "owned-v0141-measurement.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == "prepare" else ctx.run(action)
