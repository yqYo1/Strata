"""Exercise only the patched Qwen4 prefill ID mapping on B570."""
import fcntl
import sys
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "q4_dflash2"))
from screen import STATE, REPO, admit, digest, git, require, run

SOURCE = Path("/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel/engine/sycl/src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp")
LOCK = STATE.parent / "post-reboot-tuning-20261007/owned-v0141-measurement.lock"


def verify(rev):
    require(git("rev-parse", "HEAD") == rev == git("rev-parse", "@{u}"), "revision")
    require(not git("status", "--porcelain"), "dirty trial")
    for name in ("check.py", "recipe.bash", "probe.cpp", "attention.cpp", "tail.patch"):
        path = str((HERE / name).relative_to(REPO))
        require(git("hash-object", path) == git("rev-parse", rev + ":" + path), path)
    require(digest(SOURCE) == "5495544ed9d5704ae91a29f6f0ba23cd64ef78633fe9d01a094cf6d4dd740187", "G12 kernel")
    require(digest(Path("/usr/bin/patch")) == "fddc0deb3d3ddc0ab68670b10b1da2d32ff36d1218a214595ddb7f5a33a2ab86", "patch")
    require(digest(Path("/usr/bin/bash")) == "bc5945feb8bd26203ebfafea5ce1878bb2e32cb8fb50ab7ae395cfb1e1aaaef1", "shell")
    admit(STATE)


def main():
    require(sys.argv[1:] in ([], ["attention"], ["timing"]), "mode")
    full = len(sys.argv) == 2
    rev = git("rev-parse", "HEAD")
    verify(rev)
    root = Path(tempfile.mkdtemp(prefix="strata-q4-rows-"))
    print(root, flush=True)
    kernel = root / "patched.cpp"
    subprocess.run(["/usr/bin/patch", "--batch", "--fuzz=0", "-o", kernel, SOURCE,
                    HERE / "tail.patch"], timeout=10, check=True)
    text = kernel.read_text()
    require(text.count("cell_rows(idsb, a.pt,") == 2 and "cell_rows(idsb +" not in text, "callers")
    begin = text.index("SYCL_ESIMD_FUNCTION inline simd<int, 32> cell_rows(")
    rows = root / "rows.inc"
    if full:
        require(digest(kernel) == "85d0ad5c9c3ad90a52f1a6d0f2295be47dd3822a03755a5189b05a9469b71661", "patch")
        body = text[text.index("using namespace sycl::ext::intel::esimd;"):text.index("constexpr int HD")]
        end = text.index("template <int QL, int PL, bool NVFP4, unsigned Variant = 0>")
        body += text[text.index("constexpr uint32_t QT_OFF"):text.index("\n}", end)+2]
        wrapper = "strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit"
        require(body.count(wrapper) == 1, "profiling adapter")
        rows.write_text(body.replace(wrapper, "q.submit") + "\n")
    else:
        rows.write_text(text[begin:text.index("\n}", begin)+2] + "\n")
    recipe = ["/usr/bin/bash", HERE / "recipe.bash"]
    inputs = (digest(kernel), digest(rows))
    print("source", rev, inputs, flush=True)
    run(root, rev, "compile", [*recipe, "build", root, "attention" if full else "probe"], 240)
    exe = root / "q4_tail_probe"
    record = (exe.stat().st_size, digest(exe))
    print("binary", record, flush=True)
    verify(rev)
    require(inputs == (digest(kernel), digest(rows)), "rendered source")
    require(record == (exe.stat().st_size, digest(exe)), "binary")
    log = run(root, rev, "trace", [*recipe, "trace", root], 60)
    calls = [line for line in log.splitlines() if "<--- urEnqueueKernelLaunch" in line]
    marker = "attention PASS" if full else "tail PASS " + str(2051 * 2 * 2176)
    require(len(calls) == (4 if full else 1) and all("UR_RESULT_SUCCESS" in line for line in calls)
            and "UR_RESULT_ERROR" not in log and log.count(marker) == 1, "device trace or mismatch")
    for line in log.splitlines():
        if line.startswith("done attention "):
            print(line)
    require(record == (exe.stat().st_size, digest(exe)), "binary changed")
    print("verified", marker, flush=True)

    if sys.argv[1:] == ["timing"]:
        for repeat in range(2):
            verify(rev)
            require(inputs == (digest(kernel), digest(rows)), "rendered source")
            require(record == (exe.stat().st_size, digest(exe)), "binary")
            log = run(root, rev, f"timing{repeat}", [*recipe, "timing", root], 90)
            require(log.count(marker) == 1 and log.count("batch ") == 16, "incomplete timing")
            print(log, flush=True)
            require(record == (exe.stat().st_size, digest(exe)), "binary changed")


if __name__ == "__main__":
    with LOCK.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
