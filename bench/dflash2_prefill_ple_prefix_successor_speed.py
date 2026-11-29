"""Repeat the frozen direct/prefix timing on the qualified successor build."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_restore as restore

physical = restore.physical
timing, bank, require = restore.timing, restore.bank, restore.require
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_prefill_ple_prefix_speed_v3"
ROOT = bank.B / KEY.replace("_", "-")
RESTORE_SHA = "9e6185f5ec9df2621439cfc4745cef686e5c4826f92870c8aab585bf13039e32"


def previous_timing():
    receipt = timing.SPEED_ROOT / "record.json"
    require(bank.sha(receipt) == physical.successor.TIMING_SHA, "the measured V2 timing changed")
    return bank.previous.read(receipt)


def baseline():
    native, reference, timing_sha = restore.prerequisites()
    receipt = restore.ROOT / "record.json"
    proved = bank.previous.read(receipt)
    result = physical.basis.validation.committed(bank.RESULT, (restore.KEY,))
    require(bank.sha(receipt) == RESTORE_SHA and physical.basis.compact(proved) == result
            and timing.wait.retained.closed(proved, "closed")
            and proved["outcomes"]["prefix-release"]["released_during_first_park"]
            and all(proved[k] == reference[k] for k in (
                "native_source_commit", "native_build_sha256", "binary", "boot", "driver",
                "runtime_manifest", "model_assets", "dflash2_assets")),
            "require closed live RESTORE on the exact successor and runtime")
    checked = physical.basis.validation.committed(bank.RESULT, (physical.KEY,))
    previous = previous_timing()
    transient = ("stage", "source_commit", "sources", "host_passed", "host_results", "ownership_closed",
                 "active", "passed", "complete", "plans", "processes", "budgets", "plan", "decision")
    args = reference["validated_dflash2_args"]
    require(args.count(restore.FLOOR_OPT) == 1 and args[args.index(restore.FLOOR_OPT) + 1] == "4096"
            and native["base_binary"] == previous["binary"],
            "retain the ordinary timing floor and the V2 reference")
    selected = {key: value for key, value in reference.items() if key not in transient}
    return dict(selected, trace_result_sha256=checked["trace_sha256"],
                v2_clean_timing_sha256=timing_sha, v3_physical_sha256=bank.signature(checked),
                v3_restore_sha256=RESTORE_SHA)


def experiment():
    # The original controller binds its corpus path at construction. Give the
    # new run its own namespace and paths without changing the V2 verifier.
    campaign = timing.load("ple_prefix_successor_speed", timing.__file__)
    campaign.SPEED_KEY, campaign.SPEED_ROOT = KEY, ROOT
    ctx = campaign.experiment(clean=True)
    current, source_pins = ctx.current, ctx.pins
    ctx.THIS, ctx.baseline = THIS, baseline
    ctx.protocol.update(
        scope="Reproduce the three V2 direct/prefix timing pairs on the final-slot and RESTORE-checked V3. "
              "Use the ordinary 4096 MiB conversation floor with observers off. Vary only the prefix selector.",
        limits="Use the sealed V2 results to show continuity with matched settings, separately from the "
               "contemporaneous V3 direct/prefix effect. Long generation, agent sessions and adoption stay separate.",
    )

    def pins(revision):
        values = source_pins(revision)
        require(values == previous_timing()["sources"], "the original timing inputs changed")
        for name in (THIS, restore.THIS, physical.THIS, physical.successor.THIS):
            path = bank.P / name
            require(path.read_bytes() == physical.basis.validation.git("show", f"{revision}:{name}"),
                    "commit the exact successor timing input: " + name)
            values[name] = bank.sha(path)
        return values

    def normalized(command, root):
        command = [arg.replace(str(root), "<run>") for arg in command]
        command[command.index("--port") + 1] = "<port>"
        return command

    def verify(row):
        verified = current(row)
        previous = previous_timing()
        for old, new in zip(previous["plans"], row["plans"], strict=True):
            old_env = ctx.environment(previous, old)
            new_env = ctx.environment(row, new)
            require(old["arm"] == new["arm"]
                    and bank.signature(old_env) == old["environment_sha256"]
                    and {k: v.replace(str(timing.SPEED_ROOT), str(ROOT)) for k, v in old_env.items()} == new_env
                    and normalized(old["command"], timing.SPEED_ROOT) == normalized(new["command"], ROOT)
                    and ctx.configuration(previous, dict(old, root=new["root"])) == ctx.configuration(row, new),
                    "the successor changed the frozen benchmark command, configuration or environment")
        return verified

    ctx.pins, ctx.current = pins, verify
    return ctx


if __name__ == "__main__":
    timing.wait.speed.clock.main(experiment())
