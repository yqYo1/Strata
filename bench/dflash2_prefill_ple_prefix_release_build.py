"""Build the decode-handoff candidate from the measured V3 projection."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_retained as retained
import dflash2_prefill_ple_prefix_successor_continuation as sustained

bank, builder, timing, require = retained.bank, retained.builder, retained.timing, retained.require
v3, grouped = retained.v3, timing.budget.grouped
source = v3.source
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_prefill_ple_prefix_release_native_v1"
ROOT = bank.B / KEY.replace("_", "-")
TREE = ROOT / "source"
HOST_KEY = "dflash2_prefill_ple_prefix_release_host_v1"
HOST_ROOT = ROOT / "host-fixture"
TRACE_KEY = "dflash2_prefill_ple_prefix_release_trace_v1"
TRACE_ROOT = bank.B / TRACE_KEY.replace("_", "-")
SOURCE = "14b18afd7c8dcb4390aa0bdb59470c8392eac3c6"
CONTINUATION_COMMIT = "1b1b7e876"
CONTINUATION_SHA = "5e31c2c0605c2e6f19deaffd25710e68b57f78a491047f2b4fe71e32c3424711"
NATIVE_FILES = ("include/strata/ngram/ple_reader.hpp", "include/strata/kernels/ngram.hpp",
                "src/ngram/ple_reader.cpp", "src/kernels/ngram.cpp", "src/program/generate.cpp")
OVERLAYS = (*NATIVE_FILES, v3.prefix.TEST)


def host_controller():
    host = timing.load("ple_release_host", grouped.__file__)
    host.TREE, host.BUILD_ROOT, host.BUILD_KEY = TREE, ROOT, KEY
    host.HOST_ROOT, host.HOST_KEY, host.build_context = HOST_ROOT, HOST_KEY, context
    return host


def continuation_reference(base):
    path = sustained.ROOT / "record.json"
    require(bank.sha(path) == CONTINUATION_SHA, "the sealed V3 sustained result changed")
    row = bank.previous.read(path)
    require(timing.wait.retained.closed(row, "closed")
            and sustained.experiment().compact(row) == bank.previous.historic(CONTINUATION_COMMIT, sustained.KEY)
            and row["decision"] == sustained.decision(row["processes"])
            and row["decision"]["strong_case_confirmed"] and not row["decision"]["decode_preserved"]
            and row["native_source_commit"] == base["native_source_commit"]
            and row["native_build_sha256"] == bank.signature(builder.compact(base))
            and row["binary"] == base["binaries"]["strata"], "require the exact observed decode boundary")
    return row


def inputs(revision):
    base, original = retained.verified_v3()
    continuation_reference(base)
    files = base["source_files"]
    parent = source.git(bank.P, "rev-parse", SOURCE + "^").decode().strip()
    payload = dict(source.blobs(bank.P, SOURCE, files))
    hashes = bank.stage.hashed(payload)
    compiled = base["actual_inputs"]["compiled"]
    require(parent == v3.SOURCE and hashes.keys() == files.keys()
            and {p for p in hashes if hashes[p] != files[p]} == set(OVERLAYS)
            and all(compiled.get(str(v3.TREE / p)) == files[p] for p in NATIVE_FILES),
            "project only the release API, handoff and reader fixture onto the measured build")
    paths = (*base["controller_sources"], THIS, retained.THIS, sustained.THIS)
    controls = source.pin(bank.P, paths)["source_sha256"]
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            "commit the exact release build controller and prerequisite readers")

    previous, current = str(v3.ROOT), str(ROOT)
    recipe = base["recipe"]
    configure = [value.replace(previous, current) for value in recipe["configure"]]
    require(configure[2:5] == [str(TREE), "-B", str(ROOT / "build")]
            and recipe["targets"] == v3.prefix.early.base_build.primary.TARGETS,
            "relocate only the measured V3 configure recipe")
    fields = {key: base[key] for key in ("foundation", "external_inputs", "build_tools", "driver")}
    toolchain = original["toolchain"] | base["build_tools"]
    fields.update(source_commit=revision, native_base_commit=v3.SOURCE, native_source_commit=SOURCE,
                  overlay_commit=SOURCE, overlays={p: hashes[p] for p in OVERLAYS},
                  source_files=hashes, controller_sources=controls, base_binary=base["binaries"]["strata"],
                  base_build_sha256=bank.signature(builder.compact(base)), continuation_sha256=CONTINUATION_SHA,
                  object_paths_sha256=bank.signature(v3.prefix.object_paths(base, v3.ROOT)),
                  recipe=dict(configure=configure, targets=recipe["targets"],
                              environment={k: v.replace(previous, current) for k, v in recipe["environment"].items()}),
                  host_fixture_recipe=host_controller().host_recipe(configure, toolchain, hashes))
    return fields, payload, original, base


def context():
    template = v3.prefix.early.base_build
    ctx = timing.load("ple_prefix_release_build", template.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS, ctx.inputs = KEY, ROOT, TREE, NATIVE_FILES, inputs
    check_input = ctx.check

    def check(row, committed=True):
        original = check_input(row, committed=committed)
        if row["stage"] == "built":
            require(bank.signature(v3.prefix.object_paths(row, ROOT)) == row["object_paths_sha256"],
                    "rebuild every affected translation unit")
        return original

    def prepare():
        require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT),
                "inspect the existing release build")
        require({p.name for p in v3.prefix.ROOT.iterdir()} == {"record.json"},
                "retire the original V2 generation after proving reconstruction and dependency closure")
        revision = source.git(bank.P, "rev-parse", "HEAD").decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ("owned", "tmp", "cache"):
            (ROOT / name).mkdir(mode=0o700)
        for name, content in payload.items():
            target = TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        row = dict(fields, stage="prepared", active=False, commands=[], complete=False, passed=False,
                   ownership_closed=True, scope="Release a consumed 20 GiB PLE mapping at the decode handoff.",
                   retention="Keep V3 and the stock fallback through the same-build host and model admission. "
                             "Review their consumers at comparison closure.")
        check(row, committed=False)
        ctx.save(row)

    ctx.check, ctx.prepare = check, prepare
    return ctx


def trace(action):
    fixtures = timing.load("ple_release_trace", timing.fixtures.__file__)
    fixtures.KEY, fixtures.ROOT, fixtures.THIS, fixtures.ORDER = TRACE_KEY, TRACE_ROOT, THIS, ("taps",)

    def checked_build():
        native = bank.previous.read(ROOT / "record.json")
        require(timing.wait.retained.closed(native, "built"), "finish the coherent release build")
        context().check(native)
        host_controller().checked_host(native)
        return native, timing.stock_reference()["native_validation_probe"]

    fixtures.build = checked_build
    with (bank.B / "owned-v0141-measurement.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if action == "trace-prepare":
            fixtures.prepare()
        else:
            fixtures.execute("taps")


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, "use the pinned build interpreter")
    if action == "host":
        host_controller().host_fixture()
    elif action in ("trace-prepare", "trace"):
        trace(action)
    else:
        context().main(action)
