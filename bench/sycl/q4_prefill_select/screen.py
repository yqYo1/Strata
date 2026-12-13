"""Build and compare the retained Qwen4 selector and prefill-only variants."""
import hashlib
import json
import os
import time
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt"
SYCL = SOURCE / "engine/sycl"
KERNEL = SYCL / "src/kernels/cuda/qsa_select.dp.cpp"
FIXTURE = Path(__file__).with_name("screen.cpp")
ADMISSION = FIXTURE.parent.parent / "q4_prefill_admission.hpp"
GEOMETRY = STATE / "build/strata_geometry"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline():
    if digest(Path(COMPILER).read_bytes()) != "91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c":
        raise ValueError("compiler changed")
    if digest((GEOMETRY / "strata/core/geometry_selected.hpp").read_bytes()) != "4d6a3045554541973c167945854e4ad8353bfcf47b43079ad02eacb2a4c81018":
        raise ValueError("geometry changed")
    if digest(KERNEL.read_bytes()) != "d4c9f3d5b40e1bb93616c6680510c04c0e18a5d5917970eb97e92d79d7e3c8ef":
        raise ValueError("different B selection kernel")
    return FIXTURE.read_text()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def require(test, why):
    if not test:
        raise RuntimeError(why)


def check_inputs():
    require(digest(Path(sys.executable).read_bytes()) ==
            "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410", "Python")
    rev = git("rev-parse", "HEAD")
    folder = str(FIXTURE.parent.relative_to(ROOT))
    git("diff", "--exit-code", rev, "--", folder, "tools/sycl/patches")
    require(not git("ls-files", "--others", "--", folder), "unexpected fixture")
    for fi in (Path(__file__), ADMISSION, FIXTURE, FIXTURE.with_suffix(".sh"),
               FIXTURE.with_name("select.hpp")):
        name = str(fi.relative_to(ROOT))
        require(git("hash-object", name) == git("rev-parse", rev + ":" + name), name)
    for name, sha in [
        ("build-inputs.sha256", "1c7f8dd425d63e8f6a4c3af654ca64b53e7a43036bd566175454e50c4cf08193"),
        ("patches.sha256", "6255865c810b800d644dc72cf5652528674327bf4cdcc093ec44b9345960b003"),
        ("strata.sha256", "d629001855941c4b5755f2b2ca754ff0b09d9b271f91c95c2ceae9a25fd608bd"),
    ]:
        require(digest((STATE / name).read_bytes()) == sha, name)
    require((STATE / "build/strata").stat().st_size == 163011080, "reference size")
    require((STATE / "build-recipe").read_text().strip() == "55f7979173382f4b4f92d97fd8df73225d664392",
            "B recipe")
    for name in ("build-inputs.sha256", "strata.sha256", "patches.sha256"):
        subprocess.run(["sha256sum", "--check", "--status", STATE / name], cwd=ROOT, check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE).decode().strip() != "3c18849d1ec6a9d737c05a691b0f339f502da6e5":
        raise ValueError("wrong source")
    diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=SOURCE)
    if digest(diff) != "407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc":
        raise ValueError("unexpected production source")
    if subprocess.check_output(["git", "ls-files", "--others"], cwd=SOURCE):
        raise ValueError("unexpected files")
    return rev


def inputs(rev, source):
    flags = ["-std=c++20", "-O3", "-fsycl-max-parallel-link-jobs=5", "-DNDEBUG", "-fsycl", "-fsycl-targets=spir64_gen",
             "-fsycl-default-sub-group-size=32", "-fsycl-device-code-split=per_kernel",
             "-fp-model=precise", "-DSTRATA_XMX_SG16=1", "-DSTRATA_KV_NVFP4=1", "-DSTRATA_KV_FP8=1",
             "-Xsycl-target-backend=spir64_gen", "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt"]
    for path in (ADMISSION.parent, GEOMETRY, KERNEL.parent, FIXTURE.parent, SYCL / "include", SOURCE / "engine/include", SOURCE / "engine/third_party/ggml"):
        flags.extend(["-I", str(path)])
    return dict(revision=rev, generated=digest(source), flags=flags,
                admission=digest(ADMISSION.read_bytes()),
                fixture=git("rev-parse", rev + ":" + str(FIXTURE.parent.relative_to(ROOT))))


def identity(exe):
    return {"sha256": digest(exe.read_bytes()), "size": exe.stat().st_size}


def run(log, cmd, seconds):
    started = time.monotonic()
    with log.open("xb") as output:
        with subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                while proc.poll() is None:
                    require(time.monotonic() - started <= seconds, "process deadline")
                    require(log.stat().st_size < 16 << 20, "log budget")
                    time.sleep(.25)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, 9)
                    proc.wait(30)
            require(proc.returncode == 0 and log.stat().st_size < 16 << 20, (proc.returncode, log))
    return log.read_text(errors="replace")


def main():
    action, directory = sys.argv[1:]
    require(action in ("build", "check", "first", "second"), action)
    out = Path(directory).resolve()
    require(out.parent.parent == Path("/tmp") and out.parent.name.startswith("q4-prefill-select-")
            and out.name == "fixture", "private output path")
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            require(comm.read_text().strip() not in ("strata", "q4_context_gate", "q4_dflash2_pari", "q4_tail_probe", "ninja",
                                                      "prefill_sel"), "busy")
        except (FileNotFoundError, ProcessLookupError):
            pass
    rev = check_inputs()
    source = baseline().encode()
    record = inputs(rev, source)
    cpp, exe, receipt = (out / name for name in ("prefill.cpp", "prefill_sel", "build.json"))
    log = out / (action + ".log")
    if action == "build":
        out.mkdir(mode=0o700)
        cpp.write_bytes(source)
        run(log, [COMPILER, *record["flags"], cpp, "-o", exe], 720)
        require(check_inputs() == rev and cpp.read_bytes() == source, "changed during build")
        record["exe"] = identity(exe)
        require(record["exe"]["size"] <= 128 << 20, "binary budget")
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record))
        return
    record["exe"] = identity(exe)
    require(cpp.read_bytes() == source and json.loads(receipt.read_bytes()) == record, "build identity")
    for stage in ("check", "first"):
        if stage == action:
            break
        path = out / (stage + ".log")
        require((out / (stage + ".passed")).read_text() == digest(path.read_bytes()), stage)
    start = int(time.time())
    result = run(log, [exe, action], 600)
    require(check_inputs() == rev and identity(exe) == record["exe"], "input changed during run")
    kernel = subprocess.check_output(["journalctl", "-k", "--since", "@" + str(start), "--no-pager"],
                                     text=True).lower()
    for bad in ("gpu hang", "gpu reset", "devcoredump", "xe 0000:05:00.0: [drm] *error*"):
        require(bad not in kernel, bad)
    require("UR_RESULT_ERROR" not in result and "SYCL exception" not in result, "runtime failure")
    shapes = 7 if action == "check" else 4
    require(result.count("admission buffers=") == result.count("allocated buffers=") == shapes,
            "device admission")
    if action == "check":
        launches = [l for l in result.splitlines() if "<--- urEnqueueKernelLaunch" in l]
        require(len(launches) == 35 and all("UR_RESULT_SUCCESS" in l for l in launches), "trace")
        require(result.count("parity extent=") == 35, "parity")
    else:
        require(result.count("parity extent=") == 20, "warmups")
        require(result.count("sample extent=") == 200, "missing times")
    require("prefill selection PASS" in result, "unfinished")
    (out / (action + ".passed")).write_text(digest(log.read_bytes()))
    print(action, "execution and parity passed")


if __name__ == "__main__":
    main()
