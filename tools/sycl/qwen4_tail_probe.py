"""Link only the private observation target to the pinned DFlash2 generation."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from qwen4_dflash2_check import NATIVE, REPO, admit, digest, git, require

STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-dflash2"
BASE = STATE / "build"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-dflash2"
PROGRAM = SOURCE / "engine/sycl/src/program"
PATH = BASE / "observe"
EXE = PATH / "q4_tail_probe"
FIXTURE = "bench/sycl/q4_dflash2/observe.inc"
RECIPE = "tools/sycl/qwen4_tail_probe.py"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"
INPUTS = {
    "libstrata_engine.a": "bcc8231831518b89b40f2c6305e6c06bb569adb0ea4339cd5642ed6673409c84",
    "libstrata_prefill.a": "c897be25548d2e11a638b41722de5f19499c4e161d24f032def691da642f3e87",
    "libstrata_spec.a": "db7ed985f6e82c8a6e3e592608cdc977f7d32c516c54259b79cfd65ba2543c0e",
    "libstrata_kernels.a": "58c5f73bc50c6fed741af0c05a5d90a89e0c006efe4c9d454fea4c147b00d99a",
    "libstrata_core.a": "04f0945d8dd147baad49d04828deb591b4af0200112be5c2bae3b22748baca2d",
    "libstrata_kernels_cpu.a": "460cfe069164cbad14ab524f8252f5e081b0141fad024abebec0b36fb134a75a",
    "libstrata_quant.a": "cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72",
    "/usr/lib/x86_64-linux-gnu/libze_loader.so": "739cc99cf40fdd53a2d7f33525d0516f2b625da5d5f8b7c45639f3954998fac7",
    "../build-inputs.sha256": "b9fe2360bdd3f59fd8836626f15a14fe5770ba35170644b75e67fb20af83e7e1",
    "../patches.sha256": "f7941561256d79f9af2bdece86dd7b2404294c9b30302415cf3fe264d191ffa3",
    "build.ninja": "3058372df416017600aca8cf3d5f7af42549bd3a07e63101b8b88b9e53b02fc8",
    "strata_geometry/strata/core/geometry_selected.hpp": "ec352daf52ec144325b44642d3db53b11055fafaf3ebd26b1eb0359947a7f0ba"
}
NATIVE_DIFF = "2f25e43b6971020d8f3527e91bab3d850a265ca7092672e657b15888175fbf1f"


def replace(code, old, new):
    require(code.count(old) == 1, old)
    return code.replace(old, new)


def render():
    # Move the exact native state reader into one local function so the
    # restored state is observed before any further prompt can rewrite it.
    name = PROGRAM / "generate.cpp"
    require(digest(name) == "33ebd706a4fef2cef9fefc0c33676206bb792cf6eb731ba9434ec3c729820e99", name)
    src = name.read_text()
    begin = src.index("            static const bool state_hash =")
    body = src.index("                // DEBUG: a fingerprint of every part", begin)
    end = src.index("\n            }\n            const int64_t req_hits", body)
    fn = ("        auto observe = [&](bool restoring) -> int {\n"
          "            if (live.empty() || int64_t(live.size()) > ss.max_cells || !live_ok) return 1;\n" +
          src[body:end] + "\n" +
          (REPO / FIXTURE).read_text() + "\n                return 0;\n        };\n")
    src = src[:begin] + """            if (cancelled || !std::getenv("STRATA_STATE_HASH") || observe(false)) return 1;
""" + src[end + len("\n            }\n"):]
    loop = "        for (;;) {\n            if (batch_on() || (piped && pipe_inflight())) {"
    src = replace(src, loop, fn + loop)
    restore = '                    std::printf("RESTORED %zu %zu %.1f\\n", live.size(), bytes, ms());'
    src = replace(src, restore, "                    if (observe(true)) return 1;\n" + restore)
    committed = "                if (use_df2) df2.note_rows(window.data(), a + 1, p);"
    src = replace(src, committed, committed + """
                std::fprintf(stderr, "Q4 verify pos=%lld width=%d commit=%d df2=%d\\n",
                             (long long)p, T, a + 1, int(use_df2 && draft_on && !from_sfx && !chain_n));""")
    return src


def inputs():
    admit(STATE)
    for item in (FIXTURE, RECIPE):
        require(git("hash-object", item) == git("rev-parse", "HEAD:" + item), item)
    for item, pin in INPUTS.items():
        require(digest(BASE / item) == pin, item)
    subprocess.run(["sha256sum", "--check", "--status", STATE / "build-inputs.sha256",
                    STATE / "patches.sha256"], cwd=REPO, check=True)
    native = ["git", "-C", SOURCE]
    require(subprocess.check_output(native + ["rev-parse", "HEAD"], text=True).strip() == NATIVE, "Niko")
    require(not subprocess.check_output(native + ["ls-files", "--others"]), "untracked source")
    delta = subprocess.check_output(native + ["diff", "--no-ext-diff", "--binary", "HEAD"])
    require(hashlib.sha256(delta).hexdigest() == NATIVE_DIFF, "Niko patch set")
    return render()


def args():
    # Read only the checked build description. Match the diagnostic target's
    # defines, CPU options, AOT target, include search and static library order.
    ninja = (BASE / "build.ninja").read_text()

    def settings(target):
        block = ninja.split("\nbuild " + target + ": ", 1)[1].split("\n\n", 1)[0]
        return {line.split(" = ", 1)[0].strip(): shlex.split(line.split(" = ", 1)[1])
                for line in block.splitlines() if line.startswith("  ") and " = " in line}

    compile = settings("CMakeFiles/q4_context_gate.dir/src/program/generate.cpp.o")
    link = settings("q4_context_gate")
    require("-DSTRATA_Q4_CONTEXT_GATE=1" in compile["DEFINES"], "context fixture")
    require(all(lib in INPUTS for lib in link["LINK_LIBRARIES"]), "library set")
    obj = str(PATH / "observe.o")
    return [
        [COMPILER, *compile["DEFINES"], *compile["INCLUDES"], "-iquote", str(PROGRAM), *compile["FLAGS"],
         "-c", str(PATH / "observe.cpp"), "-o", obj],
        [COMPILER, *link["FLAGS"], *link["LINK_FLAGS"], obj, "-o", str(EXE), *link["LINK_LIBRARIES"]],
    ]


def verify_probe():
    require((PATH / "observe.cpp").read_text() == inputs(), "generated observation source")
    record = json.loads(git("show", "HEAD:tools/sycl/qwen4_tail_probe.json"))
    git("merge-base", "--is-ancestor", record["revision"], "HEAD")
    git("diff", "--exit-code", record["revision"], "HEAD", "--", FIXTURE, RECIPE)
    require(digest(EXE) == record["sha256"] and EXE.stat().st_size == record["size"], "probe executable")
    require(digest(PATH / "observe.cpp") == record["generated"], "probe source")
    return EXE


def build():
    import fcntl
    lock = STATE.parent / "post-reboot-tuning-20261007/owned-v0141-measurement.lock"
    with lock.open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(subprocess.run(["pgrep", "-x", "strata|q4_context_gate|q4_dflash2_pari|q4_tail_probe|ninja"],
                               stdout=subprocess.DEVNULL).returncode == 1, "another owner")
        revision = git("rev-parse", "HEAD")
        source = inputs()
        commands = args()
        PATH.mkdir(mode=0o700)
        (PATH / "observe.cpp").write_text(source)
        # This fixture uses the existing generation's static libraries and
        # class definitions. Never write to the original targets or objects.
        start = time.monotonic()
        log = PATH / "compile.log"
        with log.open("xb") as output:
            for command in commands:
                print(command, flush=True)
                cmd = ["/bin/bash", "-ec", 'source /opt/intel/oneapi/2026.2/oneapi-vars.sh --force >/dev/null; '
                       'exec "$@"', "probe", *command]
                env = dict(HOME=str(Path.home()), PATH="/usr/bin:/bin", LC_ALL="C.UTF-8")
                with subprocess.Popen(cmd, cwd=BASE, env=env, start_new_session=True,
                                      stdout=output, stderr=subprocess.STDOUT) as proc:
                    try:
                        while proc.poll() is None:
                            require(time.monotonic() - start < 1200 and log.stat().st_size < 32 << 20, "budget")
                            time.sleep(.5)
                    finally:
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait(30)
                    require(not proc.returncode and log.stat().st_size < 32 << 20, "compile/link")
        require(revision == git("rev-parse", "HEAD") and inputs() == source, "inputs changed")
        require(source == (PATH / "observe.cpp").read_text(), "generated source changed")
        print(json.dumps(dict(revision=revision, generated=digest(PATH / "observe.cpp"),
                              size=EXE.stat().st_size, sha256=digest(EXE))))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] == ["verify"]:
        print(verify_probe())
    else:
        raise SystemExit("expected build or verify")
