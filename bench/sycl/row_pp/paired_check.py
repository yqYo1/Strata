"""Isolated G25 paired PP check with the original object, no candidate modes."""

import fcntl
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_unit as unit
import pp_link
from dual_unit import ROOT, BASE, BUILD, LOCK, env, check, command, digest

CPP = HERE / "paired_check.cpp"
FILES = pp_link.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in [Path(__file__), CPP, Path(unit.__file__)]
)
QSA = BASE / "qsa_prompt_attn_esimd.dp.o"


def inputs():
    unit.validate(FILES)
    pp_link.inputs()
    src = BASE / pp_link.QSA.name
    check(
        digest(src) == "8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3"
        and src.read_text() == unit.sources()[pp_link.QSA],
        "original paired source",
    )
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    (flags,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(pp_link.QSA))]
    link = shlex.split(lines[-1])[2:-2]
    check(
        link.count("libstrata_engine.a") == 2
        and link[link.index("-o") + 1] == "strata"
        and flags[0] == link[0]
        and flags.count("-MD") == 1,
        "checked commands",
    )
    return flags[: flags.index("-MD")], link, digest(QSA)


def run():
    snapshot = inputs()
    build, original, sha = snapshot
    environment = env()
    check(
        environment["UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"] == "1"
        and environment["STRATA_COPY_ENGINE"] == environment["EnableDirectSubmission"] == "0"
        and environment["STRATA_ESIMD_LV"] == "2",
        "runtime controls",
    )
    environment.update(
        UR_ENABLE_LAYERS="UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION",
        UR_LOG_TRACING="level:info;flush:info;output:stderr",
    )
    with tempfile.TemporaryDirectory(prefix="strata-pp-checked-") as tmp:
        obj = Path(tmp) / "paired.o"
        exe = Path(tmp) / "component"
        print(command(build + ["-o", obj, "-c", CPP], BUILD, environment, 420), flush=True)
        before = digest(obj)
        link = original.copy()
        where = link.index("CMakeFiles/strata.dir/src/program/generate.cpp.o")
        link[where : where + 1] = [obj, QSA]
        link[link.index("-o") + 1] = exe
        check(digest(QSA) == sha and digest(obj) == before, "paired object inputs")
        print(command(link, BUILD, environment, 900), flush=True)

        def record():
            check(inputs() == snapshot and digest(obj) == before, "paired inputs")
            return before, sha, exe.stat().st_size, digest(exe)

        manifest = record()
        print("paired component", sys.argv[1], manifest, flush=True)
        check(record() == manifest, "prelaunch")
        start = int(time.time())
        try:
            p = subprocess.run([exe], cwd=tmp, env=environment, capture_output=True, timeout=60)
        finally:
            log = command(
                ["journalctl", "-k", "--since", f"@{start}", "--quiet", "--no-pager"], tmp, environment, 20
            )
            check(
                not re.search(
                    r"Engine reset|GuC error|GPU (hang|reset|fault)|xe .*?(error|fault|hang|timeout)",
                    log,
                    re.I,
                ),
                log[-1000:],
            )
        check(len(p.stdout) + len(p.stderr) < 4 << 20, "trace bound")
        trace = p.stderr.decode()
        summary = p.stdout.decode().strip()
        print(
            "paired trace",
            len(p.stderr),
            trace.count("urEnqueueKernelLaunch"),
            trace.count("urEnqueueUSMMemcpy"),
            p.returncode,
            summary,
            flush=True,
        )
        if p.returncode:
            print(trace[-800:], flush=True)
        check(
            p.returncode == 0
            and record() == manifest
            and re.findall(
                r"^legacy paired 32768 guards 64 varying (\d) mean [0-9.eE+-]+ at \d+ predicted [0-9.eE+-]+ LV2 [0-9.eE+-]+$",
                summary,
                re.M,
            )
            == ["0", "1"],
            "paired component",
        )
        check(
            trace.count("urEnqueueKernelLaunch") >= 2
            and "urEnqueueUSMMemcpy" in trace
            and "prompt attention on the nvfp4 DPAS" in trace
            and not re.search(
                r"UR_RESULT_ERROR|ZE_RESULT_ERROR|device lost|\[(?:ERROR|FATAL)\]|validation (?:failed|error)",
                trace,
                re.I,
            ),
            "runtime evidence",
        )
    print("paired validated", flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
