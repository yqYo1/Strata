"""Measure sustained DFlash2 decode with and without release of the PLE prefix."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_handoff as handoff

build, bank, timing, require = handoff.build, handoff.bank, handoff.timing, handoff.require
prior = build.sustained
primary, workload = prior.primary, prior.WORKLOAD
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_prefill_ple_prefix_handoff_speed_v1"
ROOT = bank.B / KEY.replace("_", "-")
ORDER = (*handoff.ORDER, *reversed(handoff.ORDER), *handoff.ORDER)


def previous():
    native = bank.previous.read(build.v3.ROOT / "record.json")
    return build.continuation_reference(native)


def baseline():
    selected = handoff.baseline()
    proof = bank.previous.read(handoff.ROOT / "record.json")
    require(timing.wait.retained.closed(proof, "closed")
            and handoff.experiment().compact(proof) == primary.basis.validation.committed(bank.RESULT, (handoff.KEY,))
            and proof["decision"] == handoff.decision(proof["processes"])
            and proof["decision"]["matched_first_reader_work"] and all(proof[k] == v for k, v in selected.items()),
            "require the closed live mapping and fallback check on this exact engine")
    reference = previous()
    fields = ("boot", "driver", "environment_template", "native_validation_probe", "configuration", "model_assets",
              "runtime_manifest", "template", "ordinary_control", "dflash2_assets", "validated_dflash2_args",
              "python_contract", "python_selected", "selected_arm")
    require(all(reference[k] == selected[k] for k in fields), "the diagnostic and sustained envelopes differ")
    result = dict({k: reference[k] for k in fields}, binary=selected["binary"],
                native_source_commit=selected["native_source_commit"], native_context_qualified=False,
                native_build_sha256=selected["native_build_sha256"],
                live_handoff_sha256=bank.signature(handoff.experiment().compact(proof)),
                v3_code_reference_sha256=build.CONTINUATION_SHA)
    old_plan = reference["plans"][1]
    old = prior.experiment()
    require(bank.signature(old.environment(result, old_plan)) == old_plan["environment_sha256"],
            "the sustained baseline must reproduce the original prefix environment")
    return result


def routes(log, samples, arm):
    release_lines = [line for line in log.splitlines() if line.startswith(handoff.RELEASE)]
    release = arm == "release"
    require(release_lines == ([handoff.HANDOFF] if release else []), "unexpected prefix release")
    if release:
        long_request = samples[-1]
        headers = list(re.finditer(primary.footer.HEADER, log, re.M))
        require(len(headers) == len(samples) >= 2 and long_request.get("workload") == workload,
                "missing sustained request boundary")
        frame = log[headers[-2].end():headers[-1].start()]
        markers = (timing.READ_MARKER, handoff.PREFILL_DONE, handoff.HANDOFF, handoff.ACTIVATE)
        require(all(frame.count(marker) == 1 for marker in markers), "missing or duplicate sustained handoff marker")
        positions = [frame.index(marker) for marker in markers]
        require(positions == sorted(positions), "release was not before the long request's DFlash2 activation")
    bare = "".join(line for line in log.splitlines(keepends=True) if not line.startswith(handoff.RELEASE))
    checked = prior.routes(bare, samples, "prefix")
    checked[workload]["released_before_draft"] = release
    return checked


def decision(processes):
    require(tuple(p["arm"] for p in processes) == ORDER
            and all(p["passed"] and p["complete"] and p["ownership_closed"] and p["native_exit_code"] == 0
                    and not p["fresh_faults"] for p in processes)
            and len({(p["native_identity"]["pid"], p["native_identity"]["start_ticks"]) for p in processes}) == len(ORDER),
            "require independent complete clean code processes")
    pairs = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        retain, release = (left, right) if left["arm"] == "retain" else (right, left)
        a, b = (next(s for s in p["evidence"]["samples"] if s.get("workload") == workload) for p in (retain, release))
        ra, rb = (p["routes"][workload] for p in (retain, release))
        tg = [p["evidence"]["decode_rates"][workload] for p in (retain, release)]
        pairs.append(dict(tg=tg, tg_ratio=tg[1] / tg[0], prefill_time_ratio=b["prompt_ms"] / a["prompt_ms"],
                          ttft_ratio=b["ttft_s"] / a["ttft_s"],
                          acceptance=[s["drafts_accepted"] / s["drafts_offered"] for s in (a, b)],
                          matched_work=all(a[k] == b[k] for k in ("request_sha256", *prior.split.WORK_FIELDS))
                          and all(ra[k] == rb[k] for k in (*prior.PREFILL_WORK, "expert_work", "prefix_reader")),
                          same_output=all(a[k] == b[k] for k in ("output_sha256", "reasoning_sha256"))))
    geomean = statistics.geometric_mean(pair["tg_ratio"] for pair in pairs)
    strong = min(min(pair["acceptance"]) for pair in pairs) >= .60
    return dict(pairs=pairs, tg_geomean_ratio=geomean, strong_case_confirmed=strong,
                repeatable_release_gain=strong and all(p["matched_work"] for p in pairs)
                and sum(p["tg_ratio"] > 1 for p in pairs) >= 2 and geomean > 1,
                sustained_70_release_all_samples=all(p["tg"][1] >= 70 for p in pairs), adopted=False)


def experiment():
    ctx = primary.experiment()
    old = prior.experiment()
    prior_current = ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.command, ctx.routes = baseline, prior.command, routes
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = prior.read_suite, decision
    ctx.protocol = dict(prior.PLAN, order=list(ORDER),
        scope="Use the exact rebuilt release candidate and regular-code input in three matched process pairs. "
              "Both arms prepare 20 GiB. Vary only the pre-exec handoff release selector.",
        route="Confirm mixed PLE reads in both arms and read release before DFlash2 activation only in the selected arm. "
              "Keep the pinned mode-16 prefill and stock DFlash2 decode.",
        decision="Keep individual PP, TTFT, sustained TG and draft work. Require strong acceptance in all six runs. "
                 "An isolated decode improvement needs matching work, more than one faster release sample and a "
                 "paired TG geometric mean ratio above one.",
        limits="One thinking-enabled sustained workload. The effect on later long requests, direct-reader comparison, "
               "weak acceptance, full context, RESTORE, agent sessions and adoption need separate evidence.")

    def environment(row, plan):
        return dict(old.environment(row, dict(plan, arm="prefix")),
                    **{handoff.SELECTOR: str(int(plan["arm"] == "release"))})

    def pins(revision):
        pinned = old.pins(revision)
        paths = (THIS, handoff.THIS, build.THIS, build.retained.THIS)
        pinned.update(bank.stage.source.pin(bank.P, paths)["source_sha256"])
        require(all(bank.sha(bank.P / name) == pinned[name] and (bank.P / name).read_bytes()
                    == primary.basis.validation.git("show", f"{revision}:{name}") for name in paths)
                and all(pinned.get(k) == v for k, v in previous()["sources"].items()),
                "the exact sustained benchmark, inputs or handoff controller changed")
        return pinned

    def current(row):
        verified = prior_current(row)
        original = previous()
        old_plan = original["plans"][1]
        old_environment = old.environment(original, old_plan)
        require(old_plan["arm"] == "prefix" and bank.signature(old_environment) == old_plan["environment_sha256"],
                "recover the measured sustained prefix environment")
        for plan in row["plans"]:
            command = [arg.replace(old_plan["root"], plan["root"]) for arg in old_plan["command"]]
            command[command.index("--port") + 1] = str(plan["port"])
            env = environment(row, plan)
            require(env.pop(handoff.SELECTOR) == str(int(plan["arm"] == "release"))
                    and env == {k: v.replace(old_plan["root"], plan["root"]) for k, v in old_environment.items()}
                    and command == plan["command"] and old.configuration(original, plan) == ctx.configuration(row, plan),
                    "an input other than the release selector changed")
        return verified

    ctx.environment, ctx.pins, ctx.current = environment, pins, current
    return ctx


if __name__ == "__main__":
    primary.clock.main(experiment())
