"""Single-use component controller. Invoke with /usr/bin/python3 -IB and HEAD."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
IC = "/opt/intel/oneapi/compiler/2026.2"
SOURCES = ["src/kernels/cpu/kq_avx2.cpp", "include/strata/kernels/cpu/kq_avx2.hpp",
           "third_party/ggml/ggml-common.h", "tools/sycl/measurement_environment.json"]
ENV = {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PATH": IC+"/bin:/usr/bin:/bin",
       "LD_LIBRARY_PATH": IC+"/lib:/opt/intel/oneapi/umf/1.2/lib", "HOME": str(Path.home()),
       "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu", "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD": "1",
       "UR_ADAPTERS_FORCE_LOAD": IC+"/lib/libur_adapter_level_zero_v2.so.0",
       "NEOReadDebugKeys": "1", "EnableDirectSubmission": "0", "ZES_ENABLE_SYSMAN": "0",
       "STRATA_SYCL_PREFILL_SAME_QUEUE": "1", "STRATA_SYCL_VERIFY_NATIVE_CAPTURE": "0",
       "SYCL_CACHE_PERSISTENT": "0"}


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT)


def guard():
    check(sys.flags.isolated and sys.dont_write_bytecode and
          sys.argv[1:] == [git("rev-parse", "HEAD").decode().strip()], "revision")
    rev = sys.argv[1]
    files = git("ls-files", str(HERE.relative_to(ROOT))).decode().splitlines()
    check(set(files) == {str(p.relative_to(ROOT)) for p in HERE.iterdir()}, "input list")
    for name in files+SOURCES+["bench/sycl/unbound_quant/gain_path.py", "bench/sycl/unbound_quant/integer_groups.py"]:
        check(git("show", rev+":"+name) == (ROOT/name).read_bytes(), name)
    for line in (HERE/"tools.sha256").read_text().splitlines():
        expected, path = line.split()
        check(sha(path) == expected, path)
    check(Path(sys.executable).samefile("/usr/bin/python3"), "interpreter")
    safety = json.loads((ROOT/SOURCES[-1]).read_text())["environment"]
    for key in ("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "EnableDirectSubmission",
                "STRATA_SYCL_PREFILL_SAME_QUEUE", "NEOReadDebugKeys", "ONEAPI_DEVICE_SELECTOR",
                "SYCL_CACHE_PERSISTENT", "STRATA_SYCL_VERIFY_NATIVE_CAPTURE"):
        check(safety[key] == ENV[key], key)


def run():
    guard()
    python = Path.home()/".local/share/strata-sycl/quality-venv/bin/python"
    check(python.is_file(), "encoder Python")
    packet = subprocess.check_output([python, "-IB", HERE/"packet.py"],
        env=dict(ENV,NUMBA_NUM_THREADS="6",OPENBLAS_NUM_THREADS="1"), timeout=120)
    check(len(packet)==3*(589824+2048+262144+128+65536+131072), "packet size")
    print("packet",len(packet),hashlib.sha256(packet).hexdigest(),flush=True)
    guard()
    # No retained project build. Verify the original recipe before retiring
    # this one temporary component binary at the end of the measurement.
    temp = Path(tempfile.mkdtemp(prefix="strata-group-"))
    print(sys.argv[1], temp, flush=True)
    exe = temp/"component"
    compiler = IC+"/bin/icpx"
    common = [compiler, "-O3", "-std=c++20", "-march=znver3", "-fp-model=precise",
              "-I"+str(ROOT/"include"), "-I"+str(ROOT/"third_party/ggml")]
    commands = [common+["-c", str(source), "-o", str(temp/obj)] for source, obj in
                [(ROOT/SOURCES[0], "control.o"), (HERE/"cpu.cpp", "cpu.o")]]
    commands.append(common+["-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-code-split=per_kernel",
                            "-Xsycl-target-backend=spir64_gen", "-device bmg-g21 -options -cl-fp32-correctly-rounded-divide-sqrt", str(HERE/"gpu.cpp"),
                            str(temp/"control.o"), str(temp/"cpu.o"), "-o", str(exe)])
    for cmd in commands:
        subprocess.run(cmd, cwd=temp, env=ENV, check=True, timeout=180)
    record = {p: (p.stat().st_size, sha(p)) for p in temp.iterdir()}
    check(set(record)=={exe,temp/"control.o",temp/"cpu.o"}, "build files")
    print("build", record, flush=True)
    def verify():
        guard()
        check(all((p.stat().st_size,sha(p)) == v for p,v in record.items()), "identity")
    for arg in ("smoke","forward","reverse"):
        verify()
        env = ENV.copy()
        if arg=="smoke":
            env["UR_ENABLE_LAYERS"]="UR_LAYER_PARAMETER_VALIDATION"
            env["UR_LOG_VALIDATION"]="level:warning;flush:warning;output:stderr"
        print("launch", arg, flush=True)
        result = subprocess.run([exe,arg], env=env, cwd=temp, timeout=180,
                                capture_output=True, input=packet)
        print(result.stdout[:12000].decode(),result.stderr[:1500].decode(),flush=True)
        rows = result.stdout.splitlines()
        modes = [] if arg=="smoke" else [0,1,2,2,1,0]*2
        if arg=="reverse":
            modes = [2-v for v in modes]
        expected = [f"up packet {v} codes 65536 scales 32 outputs 16384 exact".encode()
                    for v in range(3)]
        check(rows[1:4]==expected and len(rows)==5+3*len(modes), "packet checks")
        for i, v in enumerate(modes):
            for j, label in enumerate(("cpu packet 1", "cpu packet 4", "gpu packet 32")):
                prefix, us = rows[4+i*3+j].rsplit(b" ", 1)
                check(prefix==f"{label} {v}".encode() and 0<float(us)<1e6, "timing")
        check(result.returncode==0 and result.stdout.endswith(b"verified\n") and not result.stderr,
              (arg,result.returncode))
    verify()
    for p in record:
        p.unlink()
    temp.rmdir()


if __name__=="__main__":
    run()
