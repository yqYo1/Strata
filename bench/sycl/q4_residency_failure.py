# Host-only control-flow test. No SYCL runtime or device faults are involved.
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
BASE = Path.home() / "ghq/github.com/Niko1221/Strata/.worktree"
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
PINS = {
    "/usr/bin/g++": "ad9c7cecc1abde5f9da20189dad25b53bf0ff1c6abd7cfed5545455bbd7b1fc7",
    "/usr/bin/as": "63b1b31a8ea86adbbbe209d1de827379be1b2706f32b4b0c23b738b4a531f983",
    "/usr/bin/ld": "41e1b3cc98a1248d89ed85d25eb2b89cc198e6b84827d4ca0d11c08c57a90426",
    "/usr/libexec/gcc/x86_64-linux-gnu/13/cc1plus": "c532b1934378fc6526caa247656a2fe3d699a2a8c3c4fab7e3531a0a8d0c41a6",
    "/usr/lib/x86_64-linux-gnu/libstdc++.so.6": "a0a19f42e7000e42d63823b037626f771c2ee79be75869aed9bb16b011cc70e1",
    "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1": "96c052980c61f341ed58c5286b8c4f14d798ddfd83bd72a2e80a4a8262b0a76f",
    "/usr/lib/x86_64-linux-gnu/libc.so.6": "097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514",
    "/usr/bin/python3": "6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410",
}


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(suffix):
    src = BASE / ("qwen4-arc-0178-opt" + suffix) / "engine/sycl/src/program/generate.cpp"
    s = src.read_text()
    a = s.index("    auto res_put =")
    b = s.index("        auto res_upload =")
    put = s[a:s.index("    int32_t* d_res = nullptr;", a)]
    upload = s[b:s.index("        };\n", b) + 11]
    if not suffix:
        check(sha((put + upload).encode()) == "9feca1ef16db013237ed7b6d535aa6cd154db6d5e004b47a9d7f44d34e2566f7", src)
    return put, upload


STUB = r"""
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cstdint>
namespace sycl { struct exception { const char* what() const { return "injected"; } }; }
namespace strata::core { struct OnDevice { explicit OnDevice(int) {} }; }
namespace dpct {
    using err0 = int;
    int mode;
    struct Flag { bool load() const { return mode == 3; } } strata_common_async_failed;
    struct Event {
        void wait() { if (mode == 2) throw sycl::exception{}; }
        void wait_and_throw() { wait(); }
    };
    struct Queue {
        Event memcpy(int32_t* dst, const int32_t* src, size_t bytes) {
            if (mode == 1) throw sycl::exception{};
            if (mode == 0 && bytes == sizeof(int32_t)) *dst = *src;
            return {};
        }
    };
    Queue get_in_order_queue() { return {}; }
}
int main(int argc, char** argv) {
    dpct::mode = argv[1][0] - '0';
    std::vector<int32_t> host_res{19};
    int32_t slot = 7;
    struct Stage { int dev; int32_t* d_res; } stage{0, &slot};
    std::vector<Stage*> stages;
    int32_t* d_res = &slot;
    if (argc > 2) { stages.push_back(&stage); d_res = nullptr; }
"""
END = """
    res_upload();
    std::cout << "consumer " << slot << std::endl;
}
"""


def main():
    check(sys.executable == "/usr/bin/python3", "interpreter")
    for path, expected in PINS.items():
        check(sha(Path(path).read_bytes()) == expected, path)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).strip()
    rev = git("rev-parse", "HEAD")
    check(rev == git("rev-parse", "@{u}") and not git("status", "--porcelain"), "revision")
    check(git("show", "HEAD:" + str(HERE.relative_to(ROOT))) == HERE.read_bytes().strip(), "controller")
    put, upload = extract("")
    fixed = put.replace(".wait();", """.wait_and_throw();
            if (dpct::strata_common_async_failed.load()) {
                std::cerr << "async failure (res_put)" << std::endl;
                std::exit(1);
            }""").replace("return 1;", "std::exit(1);")
    check(extract("-panel") == (fixed, upload), "actual guard differs")
    for tag, body in (("original", put), ("guarded", fixed)):
        source = (STUB + body + upload + END).encode()
        with tempfile.TemporaryDirectory(prefix="q4-res-check-") as tmp:
            exe = Path(tmp) / "probe"
            subprocess.run(["/usr/bin/g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe],
                           input=source, env=ENV, check=True, timeout=30)
            binary = sha(exe.read_bytes())
            print(tag, sha(source), exe.stat().st_size, binary)
            for scope in ([], ["stage"]):
                for mode in range(4):
                    check(git("rev-parse", "HEAD") == rev and sha(exe.read_bytes()) == binary, "changed inputs")
                    r = subprocess.run([exe, str(mode), *scope], env=ENV, capture_output=True, timeout=5)
                    stopped = tag == "guarded" and mode != 0
                    expected = b"" if stopped else b"consumer 7\n" if mode else b"consumer 19\n"
                    check(r.returncode == int(stopped) and r.stdout == expected, (mode, r))
                    check((b"(res_put)" in r.stderr) == (mode in (1, 2) or stopped), r.stderr)
                    print(scope or ["primary"], mode, r.returncode, r.stdout.strip())
            check(sha(exe.read_bytes()) == binary and (fixed, upload) == extract("-panel"), "retirement")


if __name__ == "__main__":
    main()
