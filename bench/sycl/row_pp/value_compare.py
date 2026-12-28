"""Bit check and clean PP comparison for the V line fetches, including VNNI loads."""

import fcntl
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_check
import value_unit
import value_fetch
from dual_unit import BUILD, LOCK, ROOT, check, command, digest, env, validate

APPEND = HERE / "value_compare.inc"
FILES = paired_check.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (paired_check.__file__, __file__, value_unit.__file__, value_fetch.__file__, APPEND)
)


def fixture():
    original = paired_check.CPP.read_text()
    sig = "static int test(bool varying)"
    arg = " n, &queue, 1)"
    main = "int main() try {"
    check(all(original.count(x) == 1 for x in (sig, arg, main)), "paired fixture contract")
    oracle = (
        original.split(main)[0]
        .replace(sig, "static int test(bool varying, unsigned orient)")
        .replace(arg, " n, &queue, orient)")
    )
    return oracle + APPEND.read_text()


def checked_process(tmp, exe, name):
    environment = env()
    check(environment.pop("UR_ENABLE_LAYERS") == "UR_LAYER_PARAMETER_VALIDATION", "default observer")
    check(
        environment["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1"
        and environment["STRATA_COPY_ENGINE"] == environment["EnableDirectSubmission"] == "0"
        and environment["STRATA_ESIMD_LV"] == "2"
        and not any(
            x in environment
            for x in ("STRATA_ESIMD_DBG", "STRATA_ROW_PV", "UR_ENABLE_LAYERS", "UR_LOG_TRACING")
        ),
        "checked B570 defaults",
    )
    if name == "check":
        environment.update(
            UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
            UR_LOG_TRACING="level:info;flush:info;output:stderr",
        )
    start = int(time.time())
    try:
        p = subprocess.run([exe, name], cwd=tmp, env=environment, capture_output=True, timeout=120)
    finally:
        log = command(
            ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], tmp, environment, 20
        )
        check(
            len(log) < 8 << 20
            and not re.search(
                r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)", log, re.I
            ),
            log[-512:],
        )
    check(len(p.stdout) < 8192 and len(p.stderr) < 8 << 20, "bounded result")
    report = p.stdout.decode()
    trace = p.stderr.decode()
    print("turn", name, p.returncode, len(trace), trace.count("urEnqueueKernelLaunch"), flush=True)
    print(report, flush=True)
    if p.returncode:
        print(trace[-1200:], flush=True)
    check(
        p.returncode == 0
        and "prompt attention on the nvfp4 DPAS" in trace
        and not re.search(
            r"UR_RESULT_ERROR|ZE_RESULT_ERROR|device lost|\[(ERROR|FATAL)\]|validation (?:failed|error)",
            trace,
            re.I,
        ),
        "component or runtime failure",
    )
    records = [
        tuple(map(int, m))
        for m in re.findall(r"^PV (\d) (-?\d+) (\d) (\d) (\d+) (\d+) (\d+) (\d+)$", report, re.M)
    ]
    check(len(records) == len(re.findall(r"^PV [0-9]", report, re.M)), "invalid sample row")
    if name == "check":
        check(
            trace.count("urEnqueueKernelLaunch") >= 10
            and "urEnqueueUSMMemcpy" in trace
            and re.findall(r"^legacy paired 32768 guards 64 varying (\d)", report, re.M) == list("010101")
            and [t[:4] for t in records] == [(mode, i - 3, i, 1) for mode in (2, 0, 1) for i in range(3)],
            "checked dispatch",
        )
        return {}
    (cost,) = re.findall(r"^PV overhead (\d+)$", report, re.M)
    arm = int(name == "b")
    ids = [-3, -2, -1, *range(18)]
    launches = "012120201102021210"
    if arm:
        launches = launches.translate(str.maketrans("012", "210"))
    check(
        "urEnqueueKernelLaunch" not in trace
        and [t[:4] for t in records]
        == [
            (shape, i, j, 1 if i < 0 else 3)
            for shape in (arm, 1 - arm)
            for i, j in zip(ids, [0, 1, 2] + list(map(int, launches)), strict=True)
        ],
        "timing dispatch",
    )
    measured = {}
    for shape in (0, 1):
        data = [t for t in records if t[0] == shape and t[1] >= 0]
        check(
            all(
                t[4] == 2048 * 4096
                and t[5] > t[4] // 2
                and t[6] >= 10_000_000
                and t[6] >= 1000 * int(cost)
                and t[7] > 0
                for t in data
            ),
            "timer",
        )
        by_arm = [[t[6] for t in data if t[2] == j] for j in range(3)]
        measured[shape] = [statistics.median(s) / 3e6 for s in by_arm]
    return measured


def compare():
    validate(FILES)
    proof = paired_check.inputs()
    flags, link, original = proof
    dev = env()
    with tempfile.TemporaryDirectory(prefix="strata-row-value-fetch-") as tmp:
        root = Path(tmp)
        qsa = root / value_unit.PRODUCT_UNIT.name
        src = root / "compare.cpp"
        qsa.write_text(value_fetch.render())
        src.write_text(fixture())
        inputs = (qsa, src)
        kernel, obj = objects = tuple(f.with_suffix(".o") for f in inputs)
        exe = root / "pv"

        def source_check():
            validate(FILES)
            check(
                paired_check.inputs() == proof
                and digest(paired_check.QSA) == original
                and qsa.read_text() == value_fetch.render()
                and src.read_text() == fixture(),
                "PP inputs",
            )

        source_check()
        before = []
        for source, target in zip(inputs, objects, strict=True):
            print(
                command(
                    flags + ["-iquote", value_unit.PRODUCT_UNIT.parent, "-o", target, "-c", source],
                    BUILD,
                    dev,
                    900,
                ),
                flush=True,
            )
            before.append(digest(target))
            source_check()
        cmd = link.copy()
        where = cmd.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")
        cmd[where : where + 1] = [obj, kernel]
        cmd[cmd.index("-o") + 1] = exe
        check([digest(p) for p in objects] == before, "changed PP object")
        print(command(cmd, BUILD, dev, 900), flush=True)

        def identity():
            source_check()
            check([digest(p) for p in objects] == before, "PP objects")
            return {f.name: [f.stat().st_size, digest(f)] for f in (*inputs, *objects, exe)}

        products = identity()
        print("PV component", sys.argv[1], products, flush=True)
        results = []
        for name in ("check", "a", "b", "b", "a"):
            check(identity() == products, "PP component before")
            results.append(checked_process(tmp, exe, name))
            check(identity() == products, "PP component after")
    print("PV medians", results[1:], flush=True)
    for mode in (0, 1):
        for base, trial in ((0, 1), (0, 2), (1, 2)):
            ratios = [r[mode][trial] / r[mode][base] for r in results[1:]]
            print(
                "PV faster",
                mode,
                base,
                trial,
                ratios,
                sum(v < 1 for v in ratios) >= 3 and statistics.median(ratios) < 1,
                flush=True,
            )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare()
