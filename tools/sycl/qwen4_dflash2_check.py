"""Fail closed before launching any Qwen4 DFlash2 qualification process."""

import json
import os
from pathlib import Path
import subprocess
import sys

from qwen4_dflash2 import digest, draft_model, prepare

REPO = Path(__file__).resolve().parents[2]
RECORD = "tools/sycl/qwen4_dflash2_build.json"
# Observer generator and include are engine inputs. Only the committed
# controllers can evolve once the generation has been recorded.
CHECKS = ("bench/sycl/q4_dflash2/service.py", "tools/sycl/qwen4_arc_bench.py", "tools/sycl/qwen4_dflash2_check.py",
          "bench/sycl/q4_dflash2/rows.py", "bench/sycl/q4_dflash2/quality.py", "bench/sycl/q4_dflash2/test_quality.py",
          "bench/sycl/q4_dflash2/natural.py",
          "bench/sycl/q4_dflash2/gpu_probe.py", "bench/sycl/q4_dflash2/test_gpu_probe.py",
          "bench/sycl/q4_dflash2/test_startup.py", "bench/sycl/q4_dflash2/extent.py",
          "bench/sycl/q4_dflash2/screen.py", "bench/sycl/q4_dflash2/compare.py",
          "bench/sycl/q4_dflash2/panel.py", "bench/sycl/q4_dflash2/budget.py",
          "bench/sycl/q4_dflash2/layout.py", "bench/sycl/q4_dflash2/intervals.py",
          "bench/sycl/q4_dflash2/test_intervals.py", "bench/sycl/q4_dflash2/gdn.py",
          "bench/sycl/q4_dflash2/test_gdn.py", "bench/sycl/q4_dflash2/recurrence.py",
          "bench/sycl/q4_dflash2/test_recurrence.py", "bench/sycl/q4_dflash2/ordinary.py",
          "bench/sycl/q4_dflash2/test_ordinary.py",
          "bench/sycl/q4_dflash2/indexer.py", "bench/sycl/q4_dflash2/test_indexer.py",
          "bench/sycl/q4_dflash2/short.py", "bench/sycl/q4_dflash2/expert.py",
          "bench/sycl/q4_dflash2/test_short.py", "bench/sycl/q4_dflash2/score.py",
          "bench/sycl/q4_dflash2/methods.py", "bench/sycl/q4_dflash2/head.py",
          "bench/sycl/q4_dflash2/sweeps.py", "bench/sycl/q4_dflash2/test_sweeps.py",
          "bench/sycl/q4_dflash2/qsa.py", "bench/sycl/q4_dflash2/test_qsa.py",
          "tools/sycl/qwen4_arc.py")
PYTHON = "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410"
NATIVE = "3c18849d1ec6a9d737c05a691b0f339f502da6e5"
TRUNK = "2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def require(ok, what):
    if not ok:
        raise RuntimeError(what)


def admit(state):
    revision = git("rev-parse", "HEAD")
    record = json.loads(git("show", revision + ":" + RECORD))
    paths = ["bench/sycl/q4_dflash2", "bench/sycl/q4_prefill_admission.hpp", "tools/sycl"]
    require((state / "build-revision").read_text().strip() == record["build"], "build commit")
    git("merge-base", "--is-ancestor", record["build"], revision)
    git("diff", "--exit-code", revision, "--", *paths)
    require(not git("ls-files", "--others", "--exclude-standard", "--", *paths), "untracked controller")
    git("diff", "--exit-code", record["build"], revision, "--", *paths,
        *(":(exclude)" + p for p in (*CHECKS, RECORD)))
    for name in CHECKS:
        require(git("hash-object", name) == git("rev-parse", revision + ":" + name), name)
    require(digest(Path(sys.executable)) == PYTHON, "Python")
    require((state / "build-recipe").read_text().strip() == git("rev-parse", "HEAD:tools/sycl/qwen4_arc.sh"),
            "recipe")
    require((state / "build-source").read_text().strip() == NATIVE, "native source")
    require((state / "src-diff.sha256").read_text().strip() == record["source_diff"], "native patch set")
    require(digest(state / "build-inputs.sha256") == record["inputs"] and
            digest(state / "patches.sha256") == record["patches"], "generation manifests")
    require(digest(state / "q4_context_gate.cpp") == record["generated"], "rendered fixture")
    subprocess.run(["sha256sum", "--check", "--status", state / "build-inputs.sha256",
                    state / "patches.sha256"], cwd=REPO, check=True)
    for name in ("strata", "q4_dflash2_parity", "q4_context_gate"):
        exe = state / "build" / name
        require(exe.stat().st_size == record[name]["size"] and digest(exe) == record[name]["sha256"], name)


def main(state, assets, action, terminal):
    admit(state)
    exe = state / "build/q4_dflash2_parity"
    if action in ("mask", "gdn-trace", "gdn-check", "gdn-first", "gdn-second",
                  "score-trace", "score-check", "score-first", "score-second"):
        os.execv(exe, [str(exe), action])
    if action == "prepare":
        import numpy
        require(numpy.__version__ == "2.5.3", "packer numpy")
        for selector in ("bf16", "q4"):
            print(selector, prepare(assets, terminal, selector), flush=True)
        return
    decode_head = action in ("head-trace", "head-check", "head-first", "head-second")
    prefill_expert = action in ("expert-trace", "expert-check")
    require(decode_head or prefill_expert or action in ("bf16", "q4"), "unknown fixture")
    trunk = assets / "Unbound-Q4_K_M/strata-v0229/trunk40.gguf"
    require(trunk.stat().st_size == 24792358656 and digest(trunk) == TRUNK, "Unbound target head source")
    if prefill_expert:
        metadata = trunk.parent / "pack/native_experts.txt"
        require(digest(metadata) == "db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8",
                "expert locations")
        require(metadata.read_text().splitlines()[20].split() ==
                "19 12 12 11637096448 1769472 13881115136 14035329536 13729006080".split(), "L19 expert layout")
        require(metadata.read_text().splitlines()[8].split() ==
                "7 8 14 5326766080 3088384 7044498176 7332930304 6823183104".split(), "expert layer")
    if decode_head or prefill_expert:
        os.execv(exe, [str(exe), action, str(trunk)])
    pack = draft_model(assets, action)
    os.execv(exe, [str(exe), action, str(pack), str(trunk)])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
