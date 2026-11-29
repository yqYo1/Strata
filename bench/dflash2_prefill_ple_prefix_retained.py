"""Admit the retained V3 executable using V2's sealed build and speed evidence."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_prefix_context_build as v3

bank, builder, timing, require = v3.bank, v3.builder, v3.timing, v3.require
THIS = str(Path(__file__).resolve().relative_to(bank.P))
V2_BUILD_COMMIT = "a59f168ca"
V2_BUILD_SHA = "c1b12f59115c395f6f87cbb11df13b1f00b91fa223000345ac51ed36e71a3497"


def archived_v2():
    path = v3.prefix.ROOT / "record.json"
    require(bank.sha(path) == V2_BUILD_SHA, "the sealed V2 build receipt changed")
    row = bank.previous.read(path)
    compact = bank.previous.historic(V2_BUILD_COMMIT, v3.prefix.KEY)
    require(timing.wait.retained.closed(row, "built") and builder.compact(row) == compact
            and row["native_source_commit"] == v3.prefix.CANDIDATE,
            "recover the exact V2 build and recipe from Git")
    return row, bank.signature(compact)


def archived_v2_reference():
    row, identity = archived_v2()
    path = timing.SPEED_ROOT / "record.json"
    require(bank.sha(path) == v3.TIMING_SHA, "the sealed V2 timing changed")
    speed = bank.previous.read(path)
    compact = bank.previous.historic(v3.TIMING_COMMIT, timing.SPEED_KEY)
    decision = timing.clean_decision(speed["processes"])
    require(timing.wait.retained.closed(speed, "closed") and timing.experiment(True).compact(speed) == compact
            and decision == speed["decision"] and decision["repeated_first_gain"]
            and decision["subsequent_preserved"] and not decision["adopted"]
            and speed["native_source_commit"] == row["native_source_commit"]
            and speed["native_build_sha256"] == identity and speed["binary"] == row["binaries"]["strata"]
            and speed["driver"] == row["driver"], "require the original measured V2 generation")
    original_path = builder.original.ROOT / "record.json"
    require(bank.sha(original_path) == row["foundation"]["original_record_sha256"],
            "the original dependency receipt changed")
    original = bank.previous.read(original_path)
    external = original["external_inputs"]
    external_path = Path(external["path"])
    require(external == row["external_inputs"] and bank.sha(external_path) == external["sha256"]
            and all(bank.sha(p) == h for p, h in (original["toolchain"] | row["build_tools"]).items())
            and all(bank.sha(p) == h for p, h in bank.previous.read(external_path).items()),
            "the retained compiler, dependencies or SDK changed")
    for dep in original["dependencies"]:
        root, files = Path(dep["root"]), dep["source_sha256"]
        require(bank.stage.hashed(dict(v3.source.blobs(root, dep["revision"], files))) == files
                and all(bank.sha(root / p) == h for p, h in files.items()), "the dependency checkout changed")
    return row, original, identity


def verified_v3():
    # Run the same V3 census and source/recipe checks with the sealed predecessor.
    historical = timing.load("ple_prefix_retained_build", v3.__file__)
    historical.measured_reference = archived_v2_reference
    row = bank.previous.read(v3.ROOT / "record.json")
    require(timing.wait.retained.closed(row, "built"), "require the closed coherent V3 executable")
    original = historical.context().check(row)
    return row, original
