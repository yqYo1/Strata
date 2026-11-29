"""Rebuild the stock whole-request engine with the bounded PLE prefix."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_record_window as grouped

bank, early, require = grouped.bank, grouped.early, grouped.require
builder, source = early.builder, early.source
KEY = "dflash2_prefill_ple_prefix_native_v2"
ROOT = bank.B / KEY.replace("_", "-")
TREE = ROOT / "source"
THIS = "bench/dflash2_prefill_ple_prefix_build.py"
STOCK = "be65a4811e953e3299dea61e802d09c59071f025"
CANDIDATE = "afd9ea961795716ccb81d9bcb597ddb98ae6f63d"
HOST_SOURCE = "dd2fe3714bd44661a6ad861fc6135a938dfc2705"
HOST = bank.B / "dflash2-prefill-ple-prefix-host-v3" / "record.json"
HOST_SHA = "a9ffecde826ea02d1ff5bcaa1048096d7122d5b6a94cfce38c4a04df85f3320b"
NATIVE = (
    "include/strata/kernels/ngram.hpp",
    "include/strata/ngram/ple_reader.hpp",
    "include/strata/ngram/prefill_record_reader.hpp",
    "src/kernels/ngram.cpp",
    "src/ngram/ple_reader.cpp",
    "src/prefill/layer_major.inc",
    "src/program/generate.cpp",
)
TEST = "tests/core/prefill_record_reader_test.cpp"


def object_paths(record, root):
    return sorted(Path(p).relative_to(root / "build").as_posix()
                  for p in record["actual_inputs"]["objects"])


def inputs(revision):
    stock = bank.previous.read(grouped.BUILD_ROOT / "record.json")
    stock_commitment = grouped.validate.committed(bank.RESULT, (grouped.BUILD_KEY,))
    require(grouped.wait.retained.closed(stock, "built") and stock["native_source_commit"] == STOCK
            and builder.compact(stock) == stock_commitment, "require the owned whole-window build")
    foundation = grouped.build_context().check(stock)
    _, payload, _, _ = grouped.build_inputs(STOCK)
    files = stock["source_files"]
    require(bank.stage.hashed(payload) == files, "recover every native input from Git")
    require(bank.sha(HOST) == HOST_SHA, "the successful host fixture record changed")
    host = bank.previous.read(HOST)
    require(host["source_commit"] == HOST_SOURCE and host["complete"]
            and all(case["passed"] for case in host["fixtures"].values()), "require the frozen mixed-source fixtures")
    projected = dict(source.blobs(bank.P, CANDIDATE, files))
    require(projected.keys() == payload.keys()
            and {p for p, contents in projected.items() if contents != payload[p]} == set((*NATIVE, TEST)),
            "the prefix overlay must change only the measured reader, admission and fixture inputs")
    require(all(stock["actual_inputs"]["compiled"].get(str(grouped.TREE / p)) == files[p] for p in NATIVE),
            "the replaced files must be compiled inputs of the measured engine")
    overlays = bank.stage.hashed({p: projected[p] for p in (*NATIVE, TEST)})
    require(all(host["build_inputs"].get(str(bank.P / p)) == overlays[p]
                for p in ("include/strata/ngram/ple_reader.hpp", "include/strata/ngram/prefill_record_reader.hpp",
                          "src/ngram/ple_reader.cpp", TEST)),
            "the reader must match the passing host fixture")
    controls = source.pin(bank.P, (*stock["controller_sources"], THIS))["source_sha256"]
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            "commit the exact build controller and inherited helpers")
    original = stock["recipe"]
    old, new = str(grouped.BUILD_ROOT), str(ROOT)
    configure = [arg.replace(old, new) for arg in original["configure"]]
    require(configure[2:5] == [str(TREE), "-B", str(ROOT / "build")]
            and original["targets"] == early.base_build.primary.TARGETS,
            "relocate only the measured build paths")
    fields = {key: stock[key] for key in ("native_base_commit", "foundation", "external_inputs",
                                         "build_tools", "driver", "base_binary", "base_build_sha256")}
    fields.update(source_commit=revision, native_source_commit=CANDIDATE, overlay_commit=CANDIDATE,
                  overlays=overlays, source_files=bank.stage.hashed(projected), controller_sources=controls,
                  stock_build_sha256=bank.signature(stock_commitment), host_result_sha256=HOST_SHA,
                  object_paths_sha256=bank.signature(object_paths(stock, grouped.BUILD_ROOT)),
                  recipe=dict(configure=configure, targets=original["targets"],
                              environment={key: val.replace(old, new) for key, val in original["environment"].items()}))
    return fields, projected, foundation, stock


def context():
    ctx = bank.basis.core.source.device.load_module("prefill_ple_prefix_build", early.base_build.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS = KEY, ROOT, TREE, NATIVE
    ctx.inputs = inputs
    check_base = ctx.check

    def check(row, committed=True):
        foundation = check_base(row, committed=committed)
        if row["stage"] == "built":
            require(bank.signature(object_paths(row, ROOT)) == row["object_paths_sha256"],
                    "require the complete measured translation-unit set")
        return foundation

    def prepare():
        require(not ROOT.exists() and KEY not in grouped.validate.committed(bank.RESULT),
                "inspect any existing prefix candidate generation")
        revision = source.git(bank.P, "rev-parse", "HEAD").decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ("owned", "tmp", "cache"):
            (ROOT / name).mkdir(mode=0o700)
        for name, contents in payload.items():
            path = TREE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        row = dict(fields, stage="prepared", active=False, commands=[], complete=False, passed=False,
                   ownership_closed=True, scope="Rebuild the measured engine with bounded PLE prefix admission.",
                   retention="Keep the stock engine and this candidate through the same-build route checks "
                             "and the named 118785-token comparison.")
        check(row, committed=False)
        ctx.save(row)

    ctx.check, ctx.prepare = check, prepare
    return ctx


if __name__ == "__main__":
    (action,) = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, "use the pinned build controller interpreter")
    context().main(action)
