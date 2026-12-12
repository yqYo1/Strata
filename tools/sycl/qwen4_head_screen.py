"""Build and compare the retained Qwen4 MTP head kernel with local work-group variants."""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt"
SYCL = SOURCE / "engine/sycl"
KERNEL = SYCL / "src/kernels/cuda/native_mmvq.dp.cpp"
FIXTURE = Path(__file__).with_suffix(".cpp")
GEOMETRY = STATE / "build/strata_geometry"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def render():
    original = KERNEL.read_text()
    start = original.index("template<int KB>class MtpQ8SoAInt8;")
    kernel = original[start:original.index("\n}\nvoid b60_mtp_q8_soa_probe", start)]
    prefix = """#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
namespace i4e=sycl::ext::intel::esimd;
struct Q81Block { sycl::half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81Block)==36 && alignof(Q81Block)==4);
"""
    variants = []
    for width in (8, 4, 2, 1):
        code = kernel
        if width != 8:
            # Preserve the eight residue classes and reduction order.
            code = code.replace("WG=8,", f"WG={width},")
            begin = code.index("            i4e::simd<float,16> acc")
            end = code.index("            i4e::slm_block_store")
            body = code[code.index("                const uint8_t* block"):end]
            body = body[:body.index("                term.merge")]
            part = """            i4e::simd<float,16> partial[8/WG];
#pragma unroll
            for(int i=0;i<8/WG;++i) partial[i]=0.f;
            for(int k=0;k<KB;k+=8){
#pragma unroll
              for(int i=0;i<8/WG;++i){
                const int kb=k+sid+i*WG;
""" + body + """                term.merge(0.f,!valid);
                const i4e::simd<float,16> next=partial[i]+term;
                partial[i].merge(next,valid);
              }
            }
#pragma unroll
            for(int off=4/WG;off;off/=2){
#pragma unroll
                for(int i=0;i<off;++i) partial[i]+=partial[i+off];
            }
"""
            if width == 1:
                code = code[:begin].replace("i4e::slm_init<WG*16*4>();", "") + part + """
            i4e::scatter<float,16>(y,row*4u,partial[0],valid);
        });
}"""
            else:
                tail = code[end:].replace("sid*64,acc", "sid*64,partial[0]")
                tail = tail.replace("partial[8]", "partial[WG]").replace("v<8", "v<WG").replace("off=4;", "off=WG/2;")
                code = code[:begin] + part + tail
        variants.append(f"namespace wg{width} {{\n" + code + "\n}")
    return prefix + "\n".join(variants) + "\n" + FIXTURE.read_text()


def check_inputs():
    for path in (Path(__file__), FIXTURE, ROOT / "tools/sycl/qwen4_head_screen.sh"):
        if path.read_bytes() != subprocess.check_output(["git", "show", "HEAD:" + str(path.relative_to(ROOT))], cwd=ROOT):
            raise ValueError(path)
    for name in ("build-inputs.sha256", "strata.sha256", "patches.sha256"):
        subprocess.run(["sha256sum", "--check", "--status", STATE / name], cwd=ROOT, check=True)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE).decode().strip() != "3c18849d1ec6a9d737c05a691b0f339f502da6e5":
        raise ValueError("wrong source")
    diff = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=SOURCE)
    if digest(diff) != "407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc":
        raise ValueError("unexpected production source")
    if subprocess.check_output(["git", "ls-files", "--others"], cwd=SOURCE):
        raise ValueError("unexpected files")


def main():
    action, directory = sys.argv[1:]
    out = Path(directory).resolve()
    check_inputs()
    source = render().encode()
    cpp = out / "head.cpp"
    exe = out / "head"
    receipt = out / "receipt"
    flags = ["-std=c++20", "-O3", "-DNDEBUG", "-fsycl", "-fsycl-targets=spir64_gen",
             "-fsycl-default-sub-group-size=32", "-fsycl-device-code-split=per_kernel",
             "-fp-model=precise", "-DSTRATA_KV_NVFP4=1", "-DSTRATA_KV_FP8=1",
             "-Xsycl-target-backend=spir64_gen", "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt"]
    for path in (GEOMETRY, SYCL / "include", SOURCE / "engine/include", SOURCE / "engine/third_party/ggml"):
        flags.extend(["-I", str(path)])
    inputs = [source, Path(__file__).read_bytes(), Path(__file__).with_suffix(".sh").read_bytes(),
              (GEOMETRY / "strata/core/geometry_selected.hpp").read_bytes(), (STATE / "build-inputs.sha256").read_bytes()]
    identity = " ".join(map(digest, inputs))
    if action == "build":
        out.mkdir(mode=0o700)
        cpp.write_bytes(source)
        subprocess.run([COMPILER, *flags, cpp, "-o", exe], check=True, timeout=600)
        check_inputs()
        receipt.write_text(identity + " " + digest(exe.read_bytes()))
    elif action in ("check", "time"):
        if cpp.read_bytes() != source or receipt.read_text() != identity + " " + digest(exe.read_bytes()):
            raise ValueError("build mismatch")
        subprocess.run([exe, action], check=True, timeout=120)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
