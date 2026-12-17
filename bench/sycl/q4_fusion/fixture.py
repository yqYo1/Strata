"""Isolate Unbound decode row assembly and reduction on G17."""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt-panel"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel"
SYCL = SOURCE / "engine/sycl"
KERNEL = SYCL / "src/kernels/cuda"
FIXTURE = Path(__file__).with_suffix(".cpp")
GEOMETRY = STATE / "build/strata_geometry"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def render():
    # Extract the Niko SYCL bodies without unrelated entry points.
    def body(path, marker):
        text = (KERNEL / path).read_text()
        start = text.index(marker)
        return text[start:text.index("\n}", start)+2].replace("__dpct_inline__", "inline")

    copy = body("elementwise.dp.cpp", "__dpct_inline__ void copy_rows_from_mapped_kernel")
    add = body("s2_expert_grouped.dp.cpp", "__dpct_inline__ void add_hits_kernel")
    merge = copy.replace("copy_rows_from_mapped_kernel(", "merge_decode_rows(const sycl::float4* hits, ")
    zero = "d[i] = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);"
    assert merge.count(zero) == 1
    merge = merge.replace(zero, "d[i] = sycl::float4(0.f) + hits[row * row4 + i];")
    reduce = body("native_moe.dp.cpp", "__dpct_inline__ void combine_k10_vec4")
    return '#include "strata/sycl_doorbell.hpp"\n' + "\n".join(("constexpr int KU = 8;", copy, add, merge, reduce, FIXTURE.read_text()))


def check_inputs():
    sys.path.insert(0, str(ROOT / "tools/sycl"))
    from qwen4_dflash2_check import admit
    admit(STATE)
    if digest(Path(COMPILER).read_bytes()) != "91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c":
        raise ValueError("compiler")
    for path in (Path(__file__), FIXTURE, FIXTURE.with_suffix(".sh")):
        if path.read_bytes() != subprocess.check_output(["git", "show", "HEAD:" + str(path.relative_to(ROOT))], cwd=ROOT):
            raise ValueError(path)
    for name in ("build-inputs.sha256", "strata.sha256", "patches.sha256"):
        subprocess.run(["sha256sum", "--check", "--status", STATE / name], cwd=ROOT, check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE).decode().strip() != "3c18849d1ec6a9d737c05a691b0f339f502da6e5":
        raise ValueError("wrong source")
    diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=SOURCE)
    if digest(diff) != "f17f402671d8e078a6eb2307328622760ef7e0b98b5222e8ed26cbb32b5424b6":
        raise ValueError("unexpected production source")
    if subprocess.check_output(["git", "ls-files", "--others"], cwd=SOURCE):
        raise ValueError("unexpected files")


def main():
    action, directory = sys.argv[1:]
    out = Path(directory).resolve()
    check_inputs()
    source = render().encode()
    cpp = out / "merge.cpp"
    exe = out / "merge"
    receipt = out / "receipt"
    flags = ["-std=c++20", "-O3", "-DNDEBUG", "-fsycl", "-fsycl-targets=spir64_gen",
             "-fsycl-default-sub-group-size=32", "-fsycl-device-code-split=per_kernel",
             "-fp-model=precise", "-DSTRATA_KV_NVFP4=1", "-DSTRATA_KV_FP8=1",
             "-Xsycl-target-backend=spir64_gen", "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt"]
    for path in (GEOMETRY, SYCL / "include", SOURCE / "engine/include", SOURCE / "engine/third_party/ggml"):
        flags.extend(["-I", str(path)])
    inputs = [source, Path(COMPILER).read_bytes(), (SYCL / "include/strata/sycl_doorbell.hpp").read_bytes(), Path(__file__).read_bytes(), Path(__file__).with_suffix(".sh").read_bytes(),
              (GEOMETRY / "strata/core/geometry_selected.hpp").read_bytes(), (STATE / "build-inputs.sha256").read_bytes()]
    identity = " ".join(map(digest, inputs)) + " " + subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if action == "build":
        out.mkdir(mode=0o700)
        cpp.write_bytes(source)
        subprocess.run([COMPILER, *flags, cpp, "-o", exe], check=True, timeout=600)
        check_inputs()
        receipt.write_text(identity + f" {exe.stat().st_size} " + digest(exe.read_bytes()))
    elif action in ("check", "time"):
        if cpp.read_bytes() != source or receipt.read_text() != identity + f" {exe.stat().st_size} " + digest(exe.read_bytes()):
            raise ValueError("build mismatch")
        subprocess.run([exe, action], check=True, timeout=120)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
