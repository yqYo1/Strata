"""Probe noncooperative prefill projections with the panel generation's static libraries."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "q4_dflash2"))
from screen import PYTHON, REPO, STATE, digest, git, require, run  # noqa: E402
from qwen4_tail_probe import PROGRAM, verify_probe  # noqa: E402
from qwen4_dflash2_check import NATIVE, TRUNK  # noqa: E402

PANEL = "a47553585a6800dcd3fd08fa758501b1315078d0"
LIB = STATE / "build"
PRODUCT = STATE / "grouped" / "q4_groups"
SOURCE = HERE / "groups.cpp"
RECORD = HERE / "binary.json"
MODEL = Path.home() / ".local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M/strata-v0229"
WEIGHTS = MODEL / "trunk40.gguf"
CXX = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"
MANIFEST = """1b53bc6c32c5d0f0f8fa0d3d3150b1f3d204d3e4fc036b676a93b0dd5e6fa165  build.ninja
207b7a40b570819cc92fd2a0c8d1e5cfdf5e92a4465811b1072e5594e992c715  libstrata_core.a
0b12cac19bbf4ea65cba57773856424ba906536de24c9261865d7c325cc9eb43  libstrata_engine.a
a7da54fa6cad17caa71d2343c92e1b38045a8b54f328cebb05b09a4f1af1f9ba  libstrata_kernels.a
460cfe069164cbad14ab524f8252f5e081b0141fad024abebec0b36fb134a75a  libstrata_kernels_cpu.a
0050945ea049d599a991d7927ee988ce413dfc3ce7e3f3176eaaa638ec59e427  libstrata_prefill.a
cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72  libstrata_quant.a
db7ed985f6e82c8a6e3e592608cdc977f7d32c516c54259b79cfd65ba2543c0e  libstrata_spec.a
9c24bc264428144c8248ecfcbd9628509a5ba536caaf784bef8d0e70ecc96278  strata_geometry/strata/core/geometry_selected.hpp
739cc99cf40fdd53a2d7f33525d0516f2b625da5d5f8b7c45639f3954998fac7  /usr/lib/x86_64-linux-gnu/libze_loader.so
c8de444c687a6dd604b6efa97e6ab5cb8e274dc788e0351a0a723d9675adbd77  /opt/intel/oneapi/mkl/2026.2/include/mkl_version.h
3a47fceaeca7e604dd1e3c144741b452071fdd068afb673e4a123489a54af848  /opt/intel/oneapi/mkl/2026.2/include/oneapi/mkl/blas.hpp
170d34d91cda2090f500fddcaa5b35289bc55e6966ed828c64dd9f7c4e308cd9  /opt/intel/oneapi/mkl/2026.2/include/oneapi/mkl/blas/usm_decls.hpp
dceb2888f074ca163b7690dc9a465088f6550407c83a0b24a3372f636f4ba517  /opt/intel/oneapi/mkl/2026.2/include/oneapi/mkl/blas/usm.hpp
8d4f6a730d7a05a20479431bf86a597e9d533ef9d927addb933efe08a032cd85  /opt/intel/oneapi/mkl/2026.2/lib/libmkl_sycl.so
3ed10ef9c665624e2dc8bbe7bb14d240ef795e389596bc3c45db7ee5937fb818  /opt/intel/oneapi/mkl/2026.2/lib/libmkl_sycl_blas.so
"""
ENV = """set -euo pipefail
umask 077
ulimit -c 0
oneapi=/opt/intel/oneapi/2026.2/oneapi-vars.sh
compiler=/opt/intel/oneapi/compiler/2026.2
adapter=$compiler/lib/libur_adapter_level_zero_v2.so.0
lock=$HOME/.local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock
exec 9>"$lock"
flock -n 9
load_oneapi() {
    export PATH=/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8
    unset LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH CMAKE_PREFIX_PATH PYTHONPATH
    set +u
    # shellcheck disable=SC1090
    source "$oneapi" --force >/dev/null
    set -u
    export PYTHONDONTWRITEBYTECODE=1
    export ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_ADAPTERS_FORCE_LOAD="$adapter"
    export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0
    export STRATA_SYCL_PREFILL_SAME_QUEUE=1 STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0
    export SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=0
    export UR_LOG_LEVEL_ZERO='level:warning;flush:warning;output:stderr'
}
load_oneapi
export STRATA_COPY_ENGINE=0 STRATA_ESIMD_LV=2 STRATA_PREFILL_MMQ=0
export UR_ENABLE_LAYERS=UR_LAYER_PARAMETER_VALIDATION
export UR_LOG_VALIDATION='level:warning;flush:warning;output:stderr'
if [[ $1 == trace ]]; then
    export UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
    export UR_LOG_TRACING='level:info;flush:info;output:stderr'
fi
shift
exec "$@"
"""


def native(*args):
    return subprocess.check_output(["git", "-C", PROGRAM, *args], timeout=45)


def preflight(revision):
    require(git("rev-parse", "HEAD") == revision and digest(Path(sys.executable)) == PYTHON, "revision")
    for path in [SOURCE, Path(__file__).resolve(), HERE / "test_groups.py"]:
        require(not path.is_symlink() and git("hash-object", path) ==
                git("rev-parse", revision + ":" + str(path.relative_to(REPO))), str(path))
    rel = str(HERE.relative_to(REPO))
    git("diff", "--exit-code", revision, "--", rel)
    require(not git("ls-files", "--others", "--", rel), "untracked fixture inputs")
    verify_probe()
    require((STATE / "build-revision").read_text().strip() == PANEL, "different engine")
    require(native("rev-parse", "HEAD").decode().strip() == NATIVE, "native revision")
    require(not native("ls-files", "--others", "--", ":/") and not native("diff", "--exit-code", "--", ":/"),
            "native drift")
    patch = hashlib.sha256(native("diff", "--cached", "--binary", "--no-ext-diff", "HEAD")).hexdigest()
    require(patch == "e76f2581788966181c637de4288a77780ad7e989d02bf08840f1ab4ae5f4b7e3", "native patch set")
    for row in MANIFEST.splitlines():
        sha, path = row.split("  ")
        require(digest(LIB / path) == sha, path)
    ninja = (LIB / "build.ninja").read_text()
    gemm, = re.findall(r"^build CMakeFiles/strata_prefill.dir/src/prefill/gemm.dp.cpp.o:.*?\n((?:  .*\n)+)", ninja, re.M)
    require("STRATA_SYCL_NO_ONEMKL" not in gemm and "-fsycl" in gemm and "-fp-model=precise" in gemm, "gemm flags")
    require(not (STATE / "grouped").is_symlink(), "unsuitable output directory")


def compile_options():
    # Use the same flags and dependency ordering as the linked parity target.
    # The entire generated command input is pinned and no shell evaluates its tokens.
    ninja = (LIB / "build.ninja").read_text()
    def flags(pattern, names):
        block, = re.findall(pattern + r".*?\n((?:  .*\n)+)", ninja, re.M)
        args = []
        for name in names:
            value, = re.findall(r"^  " + name + r" = (.+)$", block, re.M)
            args.extend(shlex.split(value))
        return args
    cfg = flags(r"^build CMakeFiles/q4_dflash2_parity[.]dir/.*parity[.]cpp[.]o:", ["DEFINES", "INCLUDES", "FLAGS"])
    link = flags(r"^build q4_dflash2_parity:", ["FLAGS", "LINK_FLAGS", "LINK_LIBRARIES"])
    require("-DSTRATA_XMX_SG16=1" in cfg and "-fp-model=precise" in cfg and "-fsycl-targets=spir64_gen" in cfg and
            "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt" in link, "AOT")
    return cfg, link


def compile_fixture():
    cfg, link = compile_options()
    PRODUCT.parent.mkdir(mode=0o700)
    obj = PRODUCT.with_suffix(".o")
    subprocess.run([CXX, *cfg, "-c", SOURCE, "-o", obj], cwd=LIB, timeout=280, check=True)
    subprocess.run([CXX, obj, *link, "-o", PRODUCT], cwd=LIB, timeout=900, check=True)
    require(os.access(PRODUCT, os.X_OK) and
            PRODUCT.stat().st_size + obj.stat().st_size < 512 << 20, "fixture size or mode")
    require(set(PRODUCT.parent.iterdir()) == {PRODUCT, obj}, "unexpected build files")
    print("product", json.dumps(identity(git("rev-parse", "HEAD"))), flush=True)


def identity(revision):
    obj = PRODUCT.with_suffix(".o")
    return dict(source=revision, panel=PANEL, size=PRODUCT.stat().st_size, sha256=digest(PRODUCT),
                object_size=obj.stat().st_size, object_sha256=digest(obj))


def launch(revision, action):
    record = json.loads(git("show", revision + ":" + str(RECORD.relative_to(REPO))))
    require(not RECORD.is_symlink() and json.loads(RECORD.read_text()) == record, "record")
    source = record["source"]
    git("merge-base", "--is-ancestor", source, revision)
    git("diff", "--exit-code", source, revision, "--", str(HERE.relative_to(REPO)),
        ":(exclude)" + str(RECORD.relative_to(REPO)), "bench/sycl/q4_prefill_admission.hpp", "tools/sycl",
        "bench/sycl/q4_dflash2")
    require(not PRODUCT.is_symlink() and not PRODUCT.with_suffix(".o").is_symlink()
            and identity(source) == record, "object or executable changed")
    metadata = MODEL / "pack/native_experts.txt"
    require(not WEIGHTS.is_symlink() and WEIGHTS.stat().st_size == 24792358656 and digest(WEIGHTS) == TRUNK,
            "Unbound trunk")
    require(digest(metadata) == "db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8" and
            metadata.read_text().splitlines()[11].split() ==
            "10 12 12 7560232960 1769472 9354222848 9508437248 9202113792".split(), "expert layer")
    os.execv(PRODUCT, [str(PRODUCT), action, str(WEIGHTS)])


def expected_order(action, r, width):
    order = [0, 1, 3, 2] if width == 4 else [0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8]
    shift = r if action == "first" else 15 - r
    return [(x + shift) % width for x in order]


def validate_trace(log, chains):
    calls = [l for l in log.splitlines() if "<--- urEnqueueKernelLaunch" in l]
    require("UR_KERNEL_LAUNCH_FLAG_COOPERATIVE" not in log, "cooperative launch")
    require(all("UR_RESULT_SUCCESS" in l for l in calls), "submission failure")
    require(log.count("<--- urKernelCreateWithNativeHandle(") >= 1, "missing library kernel")
    # Flat reference for gate/up/down, then four single-launch expansions.
    require(log.split("expanded e=0")[0].count("<--- urEnqueueKernelLaunch") == 7, "reference")
    require("BoundedPrefillActivation" in log and "UnboundPrefillDQ" in log, "wrong dispatch")
    launches = 7
    for h, m in chains:
        start = f"chain {h} {m} begin\n"
        end = f"chain {h} {m} end\n"
        block = log.split(start)[1].split(end)[0]
        n = block.count("<--- urEnqueueKernelLaunch")
        require(n >= 4 * (16 if h == 0 else 1), (h, m, n))
        launches += n
    require(len(calls) == launches, "unaccounted kernels")


def parse(log, action):
    for marker in ["plain prefill start", "device Intel(R) Arc(TM) B570 Graphics", "admission buffers=7 ", "allocated buffers=7 ", "groups PASS " + action]:
        require(log.count(marker) == 1, marker)
    for error in ["UR_RESULT_ERROR", "prefill groups failed", "cuBLAS status", "SYCL exception", "Exception caught", "device lost"]:
        require(error not in log, error)
    tracing = action == "trace"
    timed = action in ("first", "second")
    experts = [0] if tracing else [0, 15] if timed else list(range(16))
    checked = re.findall(r"^expanded e=(\d+) planes=3 modes=4$", log, re.M)
    require(list(map(int, checked)) == experts, "unpack coverage")
    shapes = (0, 3) if tracing else range(4)
    modes = (0, 5, 10, 15) if tracing else range(16)
    chains = [(s, m) for s in shapes for m in modes]
    delimiters = re.findall(r"^chain (\d+) (\d+) (\w+)$", log, re.M)
    require(delimiters == [(str(s), str(m), d) for s, m in chains for d in ("begin", "end")], "chain order")
    actual = [l for l in log.splitlines() if l.startswith("stage ")]
    require(actual == [f"stage {s} {m} {label} 1 0 0" for s, m in chains for label in ("gu", "act", "down")],
            "stage mismatch")
    if tracing:
        validate_trace(log, chains)
    else:
        require("<--- urEnqueueKernelLaunch" not in log, "unexpected tracing")
    rows = [l for l in log.splitlines() if l.startswith(("batch ", "begin "))]
    if not timed:
        require(not rows, "unexpected timing")
        return
    clock, = re.findall(r"^clock ([0-9.]+)$", log, re.M)
    require(0 < float(clock) < 1000, "clock")
    tables = [[[0] * 16 for _ in range(4 if s < 0 else 16)] for s in range(-1, 4)]
    order = [(s, r, m) for s in range(-1, 4) for r in range(16)
             for m in expected_order(action, r, 4 if s < 0 else 16)]
    require(len(rows) == len(order) * 2, "batch count")
    for i, (s, r, m) in enumerate(order):
        begin, end = rows[2*i:2*i+2]
        prefix = f"{s} {r} {m}"
        reps = 512 if s < 0 else 16
        require(begin == "begin " + prefix and end.startswith(f"batch {prefix} {reps} "), "changed batch order")
        ns = int(end.split()[5])
        require(len(end.split()) == 6 and ns >= 5000000, ("batch gate", end))
        tables[s + 1][m][r] = ns
    return tables


def comparisons(tables):
    for i, width in enumerate((4, 16, 16, 16, 16)):
        for m in range(1, width):
            parents = sorted({0} | {m ^ bit for bit in (1, 2, 4, 8) if m & bit})
            eligible = True
            for b in parents:
                for data in tables:
                    a, ref = data[i][m], data[i][b]
                    wins = sum(x < y for x, y in zip(a, ref, strict=True))
                    eligible &= statistics.median(a) < statistics.median(ref) and wins >= 10
            yield i - 1, m, bool(eligible)


def execute(root, revision, action):
    cmd = ["/bin/bash", "-c", ENV, "groups", action, sys.executable, "-B", __file__, "worker", revision, action]
    log = run(root, revision, "groups-" + action, cmd, 1320 if action == "build" else 420,
              progress_timeout=None if action == "build" else 30)
    if action == "build":
        receipt, = [json.loads(l[8:]) for l in log.splitlines() if l.startswith("product ")]
        require(receipt == identity(revision), "incomplete build")
        print("built", json.dumps(receipt), flush=True)
        return
    return parse(log, action)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        revision, action = sys.argv[2:]
        require(action in ("build", "trace", "check", "first", "second"), "worker")
        lock = Path.home() / ".local/state/strata-sycl/post-reboot-tuning-20261007/owned-v0141-measurement.lock"
        require(os.path.samefile("/proc/self/fd/9", lock), "worker ownership")
        fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(revision)
        if action == "build":
            compile_fixture()
        else:
            launch(revision, action)
        return
    require(sys.argv[1:] in (["build"], ["trace"], ["screen"]), "usage: groups.py build|trace|screen")
    revision = git("rev-parse", "HEAD")
    preflight(revision)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-groups-"))
    print(root, flush=True)
    if sys.argv[1] == "build":
        require(not PRODUCT.parent.exists() and not RECORD.exists(), "trial already exists")
        execute(root, revision, "build")
        return
    execute(root, revision, "trace")
    if sys.argv[1] == "trace":
        return
    execute(root, revision, "check")
    results = [execute(root, revision, action) for action in ("first", "second")]
    for s, m, passed in comparisons(results):
        print("eligible", s, m, int(passed), flush=True)


if __name__ == "__main__":
    main()
