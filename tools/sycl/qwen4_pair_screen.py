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
    if digest(Path(COMPILER).read_bytes()) != "91ec5016b4a4fef52406e9286f3d932f8bea2da98b3a22228909f908df27832c":
        raise ValueError("compiler changed")
    if digest((GEOMETRY / "strata/core/geometry_selected.hpp").read_bytes()) != "4d6a3045554541973c167945854e4ad8353bfcf47b43079ad02eacb2a4c81018":
        raise ValueError("geometry changed")
    original = KERNEL.read_text()
    # Instantiate only the measured LV=2 NVFP4 specialization in each namespace.
    start = original.index("    if (lv == 3)")
    end = original.index("\n}", start)
    original = original[:start] + "    launch<2, 2, NVFP4>(q, b, nb);" + original[end:]
    original = original.replace("else launch_lv<false>(lv, *st, b, nb);", "else return false;")
    variants = []
    for name in ("reference", "paired"):
        code = original.replace("namespace strata::kernels {", "namespace strata::kernels::" + name + " {")
        if name == "paired":
            start = code.index("                        bq[l][0].template select<8, 16>(hh)")
            end = code.index("                    }", start)
            code = code[:start] + """                        // One output column per (half-block, head). Opposite K lanes stay zero.
                        static_assert(G == 8 && QL == 2 && NVFP4);
                        bq[l][0].template select<4, 16>(hh) = qd.template select<4, 1>(0);
                        bq[l][0].template select<4, 16>(72 + hh) = qd.template select<4, 1>(4);
                        bq[l][1].template select<4, 16>(hh) = qd.template select<4, 1>(8);
                        bq[l][1].template select<4, 16>(72 + hh) = qd.template select<4, 1>(12);
""" + code[end:]
            start = code.index("#pragma unroll 1\n                for (int h16 = 0;")
            end = code.index("            }\n        }\n    } else {\n    simd<int, 512> kall;", start)
            code = code[:start] + """                // Keep both 16-wide subproducts distinct through scaling.
                simd<int8_t, 256> dec = unpack_nvfp4_pairs<128>(pk);
                const simd<int, 64> A = dec.template bit_cast_view<int>();
                const simd<int, 128> z = 0;
                const uint32_t addr = QT_OFF + uint32_t(s * QL) * 512u;
                const simd<int, 128> hi = dpas8(z, slm_block_load<int, 128>(addr), A);
                const simd<int, 128> lo = dpas8(z, slm_block_load<int, 128>(addr + 512u), A);
                simd<float, 128> dots = hi * 254 + lo;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const simd<float, 8> part = dots.template select<8, 1>(16 * j + 8 * h);
                        const float scale = ksf[8 * j + 2 * ss + h];
                        sacc.template select<8, 1>(16 * j) += part * scale;
                    }
                }
""" + code[end:]
        variants.append(code)
    return "\n".join(variants) + "\n" + FIXTURE.read_text()


def check_inputs():
    for path in (Path(__file__), FIXTURE, ROOT / "tools/sycl/qwen4_pair_screen.sh"):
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
