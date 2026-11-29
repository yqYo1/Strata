"""Build the physical-context entrypoint on the exact timed PLE prefix source."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_check as timing

prefix = timing.build
bank, builder, source, require = prefix.bank, prefix.builder, prefix.source, prefix.require
KEY = "dflash2_prefill_ple_prefix_native_v3"
ROOT = bank.B / KEY.replace("_", "-")
TREE = ROOT / "source"
THIS = str(Path(__file__).resolve().relative_to(bank.P))
SOURCE = "a5af7bf61e4cc1e1f293b31780d17c56092f919c"
OVERLAYS = ("src/program/generate.cpp",)
TIMING_COMMIT = "03528aceab38c5453e4122fa04598864a34fb60a"
TIMING_SHA = "620439ba102ad27c600440487bf743090af53f2fcfde19df16392a1955038297"


def measured_reference():
    native = bank.previous.read(prefix.ROOT / "record.json")
    original = prefix.context().check(native)
    build_sha = bank.signature(builder.compact(native))
    receipt = timing.SPEED_ROOT / "record.json"
    require(bank.sha(receipt) == TIMING_SHA, "the sealed clean timing receipt changed")
    speed = bank.previous.read(receipt)
    compact = bank.previous.historic(TIMING_COMMIT, timing.SPEED_KEY)
    decision = timing.clean_decision(speed["processes"])
    require(timing.wait.retained.closed(native, "built") and timing.wait.retained.closed(speed, "closed")
            and timing.experiment(True).compact(speed) == compact
            and decision == speed["decision"] and decision["repeated_first_gain"]
            and decision["subsequent_preserved"] and not decision["adopted"]
            and speed["native_source_commit"] == native["native_source_commit"] == prefix.CANDIDATE
            and speed["native_build_sha256"] == build_sha and speed["binary"] == native["binaries"]["strata"]
            and speed["driver"] == native["driver"],
            "require the exact measured V2 engine and closed throughput decision")
    return native, original, build_sha


def inputs(revision):
    native, original, build_sha = measured_reference()
    files = native["source_files"]
    prior = bank.stage.hashed(dict(source.blobs(bank.P, prefix.CANDIDATE, files)))
    payload = dict(source.blobs(bank.P, SOURCE, files))
    hashes = bank.stage.hashed(payload)
    require(prior == files and hashes.keys() == files.keys()
            and {p for p in hashes if hashes[p] != files[p]} == set(OVERLAYS)
            and all(native["actual_inputs"]["compiled"].get(str(prefix.TREE / p)) == files[p]
                    for p in OVERLAYS),
            "recover every V2 input and only replace the compiled generator")

    paths = (*native["controller_sources"], THIS, timing.THIS, timing.budget.THIS, timing.fixtures.THIS)
    controls = source.pin(bank.P, paths)["source_sha256"]
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            "commit the exact successor build controller and prerequisites")
    base_recipe = native["recipe"]
    old, new = str(prefix.ROOT), str(ROOT)
    command = [arg.replace(old, new) for arg in base_recipe["configure"]]
    require(command[2:5] == [str(TREE), "-B", str(ROOT / "build")]
            and base_recipe["targets"] == prefix.early.base_build.primary.TARGETS,
            "relocate only the measured configure recipe")
    fields = {k: native[k] for k in ("foundation", "external_inputs", "build_tools", "driver")}
    fields.update(source_commit=revision, native_base_commit=prefix.CANDIDATE,
                  native_source_commit=SOURCE, overlay_commit=SOURCE, source_files=hashes,
                  overlays={p: hashes[p] for p in OVERLAYS}, controller_sources=controls,
                  base_binary=native["binaries"]["strata"], base_build_sha256=build_sha,
                  clean_timing_sha256=TIMING_SHA,
                  object_paths_sha256=bank.signature(prefix.object_paths(native, prefix.ROOT)),
                  recipe=dict(configure=command, targets=base_recipe["targets"],
                              environment={k: v.replace(old, new) for k, v in base_recipe["environment"].items()}))
    return fields, payload, original, native


def context():
    base = prefix.early.base_build
    ctx = bank.basis.core.source.device.load_module("ple_prefix_physical_build", base.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS, ctx.inputs = KEY, ROOT, TREE, OVERLAYS, inputs
    inherited_check = ctx.check

    def check(row, committed=True):
        original = inherited_check(row, committed=committed)
        if row["stage"] == "built":
            require(bank.signature(prefix.object_paths(row, ROOT)) == row["object_paths_sha256"],
                    "require the complete measured translation-unit set")
        return original

    def prepare():
        require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT),
                "inspect any previous physical-context build first")
        revision = source.git(bank.P, "rev-parse", "HEAD").decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ("owned", "tmp", "cache"):
            (ROOT / name).mkdir(mode=0o700)
        for name, contents in payload.items():
            target = TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
        row = dict(fields, stage="prepared", active=False, commands=[], complete=False, passed=False,
                   ownership_closed=True, scope="Rebuild the V2 timed engine with the physical diagnostic call.",
                   retention="Keep V3, measured V2 and the whole-window fallback through the successor checks. "
                             "Review at the first failed gate or their comparison closure.")
        check(row, committed=False)
        ctx.save(row)

    ctx.check, ctx.prepare = check, prepare
    return ctx


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, "use the pinned build interpreter")
    context().main(action)
