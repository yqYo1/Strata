"""Probe existing grouped XMX products with the panel generation's static libraries."""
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


def expected_order(action, r):
    order = [0, 1, 10, 2, 9, 3, 8, 4, 7, 5, 6]
    if (action == "second") != bool(r % 2):
        order.reverse()
    shift = r // 2 if action == "first" else 10 - r // 2
    return [(x + shift) % 11 for x in order]


def validate_trace(log):
    markers = re.findall(r"^group (\w+) (\d+) (\d+)$", log, re.M)
    expected = []
    for shape in range(2):
        for mode in (3, 5, 7, 10):
            for name, needed in (("gu", (mode - 3) & 2), ("act", True), ("down", (mode - 3) & 4)):
                if not needed:
                    continue
                expected.extend([(name, str(shape), str(mode)), ("end", str(shape), str(mode))])
                begin = f"group {name} {shape} {mode}\n"
                finish = f"group end {shape} {mode}\n"
                require(log.count(begin) == 1 and finish in log.split(begin)[1], "missing trace block")
                block = log.split(begin)[1].split(finish)[0]
                launches = [l for l in block.splitlines() if "<--- urEnqueueKernelLaunch" in l]
                n = 16 if name == "act" and mode != 10 else 1
                require(len(launches) == n and all("UR_RESULT_SUCCESS" in l for l in launches), (name, n, len(launches)))
    require(markers == expected, "changed grouped dispatch")


def parse(log, action):
    for marker in ["B570", "admission buffers=7 ", "allocated buffers=7 ", "groups PASS " + action]:
        require(marker in log, marker)
    for error in ["UR_RESULT_ERROR", "prefill groups failed", "cuBLAS status", "SYCL exception", "Exception caught", "device lost"]:
        require(error not in log, error)
    tracing = action == "trace"
    shapes = range(2 if tracing else 3)
    modes = [0, 3, 5, 7, 10] if tracing else range(11)
    stage = re.findall(r"^stage (\d+) (\d+) (\w+) ([01]) (\S+) (\S+)$", log, re.M)
    expected = [(s, m, label) for s in shapes for m in modes for label in ("gu", "act", "down")]
    for (s, m, label), (a, b, c, same, l2, mx) in zip(expected, stage, strict=True):
        require((int(a), int(b), c) == (s, m, label), "changed stage")
        if m <= 4 or (m in (7, 8) and c != "down"):
            require(int(same) == 1, "reference or activation changed")
        require(all(0 <= float(y) <= 2.e-3 for y in (l2, mx)), "invalid row error")
    if tracing:
        validate_trace(log)
    else:
        require("<--- urEnqueueKernelLaunch" not in log, "unexpected tracing")
    samples = [tuple(map(int, line.split()[1:])) for line in log.splitlines() if line.startswith("batch ")]
    if action not in ("first", "second"):
        require(not samples, "timed validation")
        return
    clock, = re.findall(r"^clock ([0-9.]+)$", log, re.M)
    require(0 < float(clock) < 1000, "clock")
    tables = [[[] for _ in range(11)] for _ in shapes]
    positions = [(s, r, m, (160, 24, 16)[s]) for s in shapes for r in range(22) for m in expected_order(action, r)]
    for expected, sample in zip(positions, samples, strict=True):
        s, _, m, k = expected
        require(sample[:-1] == expected and sample[-1] >= 5000000, ("batch gate", expected, sample))
        tables[s][m].append(sample[-1] / k)
    return tables


def edges():
    yield from ((1, 0), (2, 1), (3, 2))
    for f in range(8):
        for bit in (1, 2, 4):
            if f & bit:
                yield 3 + f, 3 + (f ^ bit)
    for m in range(2, 11):
        yield m, 0


def compare(tables):
    for m, ref in edges():
        for shape in range(3):
            stats = []
            for table in tables:
                a, b = table[shape][m], table[shape][ref]
                ratio = statistics.median(a) / statistics.median(b)
                wins = sum(x < y for x, y in zip(a, b, strict=True))
                stats.append((round(ratio, 6), wins, ratio < 1 and wins >= 14))
            print("edge", m, ref, shape, *stats, flush=True)


def execute(root, revision, action):
    cmd = ["/bin/bash", "-c", ENV, "groups", action, sys.executable, "-B", __file__, "worker", revision, action]
    log = run(root, revision, "groups-" + action, cmd, 1320 if action == "build" else 600)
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
    require(sys.argv[1:] in (["build"], ["screen"]), "usage: groups.py build|screen")
    revision = git("rev-parse", "HEAD")
    preflight(revision)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-groups-"))
    print(root, flush=True)
    if sys.argv[1] == "build":
        require(not PRODUCT.parent.exists() and not RECORD.exists(), "trial already exists")
        execute(root, revision, "build")
        return
    execute(root, revision, "trace")
    execute(root, revision, "check")
    compare([execute(root, revision, action) for action in ("first", "second")])


if __name__ == "__main__":
    main()
