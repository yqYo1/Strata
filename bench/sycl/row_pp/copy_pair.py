"""Isolate pageable D2H integrity without any attention arithmetic."""

import fcntl
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from run import ROOT, LOCK, IC, guard, check, command, digest, git, env

SOURCE = HERE / "copy_pair.cpp"


def identity():
    guard(overlay=True)
    for path in (Path(__file__), SOURCE):
        check(
            path.resolve() == path
            and path.read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + str(path.relative_to(ROOT))),
            path,
        )


def inspect(exe, arm, cycles, config):
    start = int(time.time())
    print("start", arm, cycles, start, flush=True)
    try:
        p = subprocess.run(
            [exe, str(arm), str(cycles)],
            env=config,
            cwd=exe.parent,
            timeout=180,
            capture_output=True,
            text=True,
        )
    finally:
        log = command(
            ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], exe.parent, config, 20
        )
        check(
            not re.search(
                r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)|"
                r"segfault|Out of memory|Killed process",
                log,
                re.I,
            ),
            "journal",
        )
    trace = p.stderr
    launches = trace.count("urEnqueueKernelLaunch")
    copies = trace.count("urEnqueueUSMMemcpy")
    print("runtime", p.returncode, launches, copies, len(trace), flush=True)
    print(p.stdout[:4096], flush=True)
    if p.returncode:
        print(trace[-1000:], flush=True)
    check(
        p.returncode == 0
        and len(trace) < 16 << 20
        and len(p.stdout) < 4096
        and not re.search(
            r"UR_RESULT_ERROR|ZE_RESULT_ERROR|device lost|\[(ERROR|FATAL)\]|validation (failed|error)",
            trace,
            re.I,
        ),
        "runtime",
    )
    if cycles == 2:
        check(min(launches, copies) >= 2 * cycles, "queue coverage")
    else:
        check(launches == copies == 0, "unexpected tracing")
    line = re.fullmatch(r"copy (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)\n", p.stdout)
    check(line is not None, "result")
    a, c, n, w, u, minor, major = map(int, line.groups())
    expected = (cycles * 2048 - (40 if cycles == 160 else 0)) * 16 * 256
    check((a, c, n) == (arm, cycles, expected) and min(w, u) > 0 and minor >= 0 and major >= 0, "coverage")


def main():
    identity()
    config = env()
    check(
        config["UR_ENABLE_LAYERS"] == "UR_LAYER_PARAMETER_VALIDATION"
        and config["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1"
        and config["STRATA_COPY_ENGINE"] == config["EnableDirectSubmission"] == "0"
        and config["ONEAPI_DEVICE_SELECTOR"] == "level_zero:gpu",
        "runtime configuration",
    )
    checked = dict(
        config,
        UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
        UR_LOG_TRACING="level:info;flush:info;output:stderr",
    )
    plain = config.copy()
    del plain["UR_ENABLE_LAYERS"]
    with tempfile.TemporaryDirectory(prefix="strata-pp-transfer-") as tmp:
        exe = Path(tmp) / "component"
        args = [
            IC + "/bin/icpx",
            "-O3",
            "-std=c++20",
            "-march=znver3",
            "-ffp-contract=off",
            "-fsycl",
            "-fsycl-targets=spir64_gen",
            "-fsycl-device-code-split=per_kernel",
            "-Xsycl-target-backend=spir64_gen",
            "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt",
            SOURCE,
            "-o",
            exe,
        ]
        print("build", sys.argv[1], tmp, flush=True)
        print(command(args, tmp, config, 300), flush=True)

        def record():
            identity()
            return {p.name: (p.stat().st_size, digest(p)) for p in (SOURCE, exe)}

        manifest = record()
        print("copy manifest", manifest, flush=True)
        for n, arms in ((2, (0, 1, 2)), (160, (0, 1, 2, 0, 0, 2, 1, 0))):
            for arm in arms:
                check(record() == manifest, "before transfer")
                inspect(exe, arm, n, checked if n == 2 else plain)
                check(record() == manifest, "after transfer")
    print("copy complete", flush=True)


if __name__ == "__main__":

    def expire(*_):
        raise TimeoutError("paired transfer")

    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(2880)
        main()
        signal.alarm(0)
