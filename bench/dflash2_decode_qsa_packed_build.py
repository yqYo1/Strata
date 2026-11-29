"""Build the qualified packed selector on the measured V3 inference source."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_retained as retained

bank, builder, timing, require = retained.bank, retained.builder, retained.timing, retained.require
source = retained.v3.source
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = "dflash2_decode_qsa_packed_native_v1"
ROOT = bank.B / KEY.replace("_", "-")
TREE = ROOT / "source"
NATIVE = "2bc5c88f40ba84b58a842459ea5efab1d10c3e84"
FILES = ("include/strata/core/verify.hpp", "include/strata/core/verify_window_policy.hpp",
         "include/strata/kernels/qsa_select.hpp", "src/core/verify.cpp", "src/kernels/sycl/qsa_select.cpp")
POLICY_TEST = "tests/core/verify_window_policy_test.cpp"
COMPONENT = "a780fc949"
COMPONENT_KEY = "decode_qsa_topk_packed_v1"


def component_proof():
    row = bank.previous.historic(COMPONENT, COMPONENT_KEY)
    require(timing.wait.retained.closed(row, "closed") and row["profile"]["passed"]
            and len(row["decision"]) == 8 and all(d["eligible"] for d in row["decision"])
            and all(p["passed"] and not p["fresh_faults"] for p in row["processes"]),
            "require the closed three-process eight-shape selector decision")
    return row


def inputs(revision):
    base, original = retained.verified_v3()
    component = component_proof()
    paths = base["source_files"]
    parent = source.git(bank.P, "rev-parse", NATIVE + "^").decode().strip()
    payload = dict(source.blobs(bank.P, NATIVE, paths))
    hashes = bank.stage.hashed(payload)
    selector = "src/kernels/sycl/qsa_select.cpp"
    component_source = dict(source.blobs(bank.P, component["native_source_commit"], (selector,)))
    require(parent == base["native_source_commit"] and hashes.keys() == paths.keys()
            and {p for p in paths if hashes[p] != paths[p]} == {*FILES, POLICY_TEST}
            and bank.stage.hashed(component_source)[selector] == paths[selector],
            "apply only the decode selector and its policy check to the measured source")
    controls = source.pin(bank.P, (*base["controller_sources"], THIS, retained.THIS))["source_sha256"]
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            "commit the current build controller and its prerequisite readers")

    old, new = str(retained.v3.ROOT), str(ROOT)
    recipe = base["recipe"]
    configure = [arg.replace(old, new) for arg in recipe["configure"]]
    require(configure[2:5] == [str(TREE), "-B", str(ROOT / "build")]
            and recipe["targets"] == retained.v3.prefix.early.base_build.primary.TARGETS,
            "relocate only the verified V3 build recipe")
    fields = {key: base[key] for key in ("foundation", "external_inputs", "build_tools", "driver")}
    fields.update(source_commit=revision, native_base_commit=parent, native_source_commit=NATIVE,
                  overlay_commit=NATIVE, overlays={p: hashes[p] for p in (*FILES, POLICY_TEST)},
                  source_files=hashes, controller_sources=controls, base_binary=base["binaries"]["strata"],
                  base_build_sha256=bank.signature(builder.compact(base)),
                  component_commit=COMPONENT, component_sha256=bank.signature(component),
                  object_paths_sha256=bank.signature(retained.v3.prefix.object_paths(base, retained.v3.ROOT)),
                  recipe=dict(configure=configure, targets=recipe["targets"], environment={
                      k: v.replace(old, new) for k, v in recipe["environment"].items()}))
    return fields, payload, original, base


def context():
    template = retained.v3.prefix.early.base_build
    ctx = timing.load("decode_qsa_packed_native", template.__file__)
    ctx.ROOT, ctx.KEY, ctx.TREE, ctx.OVERLAYS, ctx.inputs = ROOT, KEY, TREE, FILES, inputs
    original_check = ctx.check

    def check(row, committed=True):
        original = original_check(row, committed=committed)
        if row["stage"] == "built":
            require(bank.signature(retained.v3.prefix.object_paths(row, ROOT)) == row["object_paths_sha256"],
                    "rebuild the complete translation-unit closure")
        return original

    def prepare():
        require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT),
                "inspect any existing packed-selector build")
        revision = source.git(bank.P, "rev-parse", "HEAD").decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ("owned", "tmp", "cache"):
            (ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            target = TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        row = dict(fields, stage="prepared", active=False, commands=[], complete=False, passed=False,
                   ownership_closed=True, scope="Change only the DFlash2 decode selector on the measured V3 source.",
                   retention="Keep V3 and the stock fallback through the same-build admission and timing gates.")
        check(row, committed=False)
        ctx.save(row)

    ctx.check, ctx.prepare = check, prepare
    return ctx


if __name__ == "__main__":
    require(sys.executable == bank.basis.reference.model.PYTHON, "use the pinned build interpreter")
    context().main(*sys.argv[1:])
