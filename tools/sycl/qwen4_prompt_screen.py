"""Build and compare the retained Qwen4 prompt kernel with local NVFP4 variants."""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
STATE = Path.home() / ".local/state/strata-sycl/qwen4-arc-0178-opt"
SOURCE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt"
SYCL = SOURCE / "engine/sycl"
KERNEL = SYCL / "src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp"
FIXTURE = Path(__file__).with_suffix(".cpp")
GEOMETRY = STATE / "build/strata_geometry"
COMPILER = "/opt/intel/oneapi/compiler/2026.2/bin/icpx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def render():
    original = KERNEL.read_text()
    # Instantiate only the measured LV=2 NVFP4 specialization in each namespace.
    start = original.index("    if (lv == 3)")
    end = original.index("\n}", start)
    original = original[:start] + "    launch<2, 2, NVFP4>(q, b, nb);" + original[end:]
    original = original.replace("else launch_lv<false>(lv, *st, b, nb);", "else return false;")
    variants = []
    for name in ("reference", "parallel_max", "integer_pv", "combined"):
        code = original.replace("namespace strata::kernels {", "namespace strata::kernels::" + name + " {")
        if name in ("parallel_max", "combined"):
            start = code.index("                simd<float, 16> mx = -INFINITY;")
            end = code.index("                const simd<float, 16> m_new", start)
            code = code[:start] + """                simd<float, 128> partial = -INFINITY;
#pragma unroll 1
                for (int b = 0; b < 16; ++b)
                    partial = max(partial, slm_block_load<float, 128>(S_OFF + b * 512u));
                simd<float, 16> mx = partial.template select<16, 1>(0);
#pragma unroll
                for (int r = 1; r < 8; ++r)
                    mx = max(mx, simd<float, 16>(partial.template select<16, 1>(16 * r)));
""" + code[end:]
        if name in ("integer_pv", "combined"):
            start = code.index("            simd<float, 128> f0 = 0.0f;")
            end = code.index("            for (int i = 0; i < 8; ++i)", start)
            code = code[:start] + """            static_assert(G == 8 && PL == 2);
            const simd<int, 64> high = ap[0][0].template bit_cast_view<int>();
            const simd<int, 64> low = ap[1][0].template bit_cast_view<int>();
            const simd<int, 128> weighted = dpas8(z, B, high) * 254;
            const simd<float, 128> f0 = dpas8(weighted, B, low);
#pragma unroll
""" + code[end:]
            start = code.index("                if constexpr (G > 8) {", code.index("const simd<float, 128> f0 = dpas8"))
            end = code.index("            }\n        }\n        return;", start)
            code = code[:start] + code[end:]
        variants.append(code)
    return "\n".join(variants) + "\n" + FIXTURE.read_text()


def check_inputs():
    for path in (Path(__file__), FIXTURE, ROOT / "tools/sycl/qwen4_prompt_screen.sh"):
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
    cpp = out / "prompt.cpp"
    exe = out / "prompt"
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
