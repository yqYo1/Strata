"""Serial serve, one forced hit after eviction. No physical GPU access."""
import subprocess
import sys
import tempfile
from pathlib import Path

from q4_residency_failure import BASE, ENV, PINS, ROOT, check, sha

SRC = BASE / "qwen4-arc-0178-opt-panel/engine/sycl/src/program/generate.cpp"
PIN = "9278a072af70157a347121a2260ca845b6de7bc936f4375f5ee6ff35f5981b24"


def verify():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).strip()
    check(sys.executable == "/usr/bin/python3" and sha(SRC.read_bytes()) == PIN, "inputs")
    check(not git("status", "--porcelain") and git("rev-parse", "@{u}") == git("rev-parse", "HEAD"), "tree")
    for name in ("failure", "lag"):
        p = "bench/sycl/q4_residency_" + name + ".py"
        check(git("show", "HEAD:" + p) == (ROOT / p).read_bytes().strip(), p)
    return git("rev-parse", "HEAD")


PATCH = Path(__file__).with_name("42-qwen4-decode-publication.patch")


def fixture(serial, fixed):
    s = SRC.read_text()
    if fixed:
        check(sha(Path("/usr/bin/patch").read_bytes()) ==
              "fddc0deb3d3ddc0ab68670b10b1da2d32ff36d1218a214595ddb7f5a33a2ab86", "patch")
        check(subprocess.check_output(["git", "show", "HEAD:" + str(PATCH.relative_to(ROOT))],
                                     cwd=ROOT) == PATCH.read_bytes(), "patch source")
        s = subprocess.check_output(["/usr/bin/patch", "--batch", "--fuzz=0", "--silent",
                                     "-o", "-", SRC], input=PATCH.read_bytes(), env=ENV).decode()
    flags = s[s.index("bool adapt_nowait()"):s.index("/// --adapt-async: one background")]
    start = s.index("if (wait) adapt_ev->wait_and_throw();", s.index("int64_t adapt_rounds = 0;") if serial else 0)
    if serial:
        gate = s[start:s.index("            if (trace_pending)\n                std::fprintf", start)]
        pos = s.rindex("// (STRATA_ADAPT_NOWAIT=1:")
        decision = s[s.index("\n", pos):s.index("if (!ver.run(", pos)]
    else:
        gate = s[start:s.index("            if (obs) {", start)]
        pos = s.index("auto apply0 = exchange_timing")
        decision = s[s.index("\n", pos):s.index("if (exchange_timing) exchange.apply.add", pos)]
    if fixed and serial:
        check("strata_common_async_failed" in gate, "generate async guard")
    return ("""
#include <algorithm>
#include <cstdlib>
#include <vector>
#include <cstdio>
namespace sycl::info {
    namespace event { struct command_execution_status {}; }
    enum class event_command_status { pending, complete };
}
namespace dpct { struct { bool load() { return false; } } strata_common_async_failed; }
struct Event {
    bool done;
    void wait_and_throw() { done=true; }
    template<class> auto get_info() {
        using S=sycl::info::event_command_status;
        return done?S::complete:S::pending;
    }
};
""" + flags + """
int main(int argc,char** argv) {
    Event ev{argv[1][0]=='1'};
    Event* adapt_ev=&ev;
    std::vector<int> pending{1};
    int pending_age=0,exchange=0;
    bool exchange_timing=false;
    int device[2]={7,-1},host[2]={-1,-1};
    int* d_res=device;
    std::vector<int> stages;
    bool trace_pending=false;
    auto apply_pending=[&](bool wait,int* obs=nullptr) {
""" + gate + """
        host[1]=7;
        std::copy_n(host,2,device);
        pending.clear();
    };
    if(argv[2][0]=='1') apply_pending(true);
    else { """ + decision + """
    }
    // By the time the old expert is requested, slot 7 contains expert 1.
    ev.wait_and_throw();
    if(device[0]==7) puts("stale");
    else if(device[0]==-1 && device[1]==7 && pending.empty()) puts("published");
    else return 2;
}
""").encode()


def main():
    rev = verify()
    for path, expected in PINS.items():
        check(sha(Path(path).read_bytes()) == expected, path)
    for serial in (False, True):
        for fixed in (False, True):
            run(rev, serial, fixed)


def run(rev, serial, fixed):
    source = fixture(serial, fixed)
    with tempfile.TemporaryDirectory(prefix="q4-lag-") as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(["/usr/bin/g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe],
                       input=source, env=ENV, check=True, timeout=30)
        binary = sha(exe.read_bytes())
        print(rev, serial, fixed, sha(source), exe.stat().st_size, binary)
        for lag, nowait in [(1, 0), (2, 0), (1, 1)]:
            env = dict(ENV, STRATA_ADAPT_LAG=str(lag), STRATA_ADAPT_NOWAIT=str(nowait))
            for ready in range(2):
                for block in range(2):
                    check(verify() == rev and sha(exe.read_bytes()) == binary, "changed")
                    out = subprocess.check_output([exe, str(ready), str(block)], env=env, timeout=5)
                    stale = not fixed and not block and (lag == 2 or (nowait and not ready))
                    check(out == (b"stale\n" if stale else b"published\n"), out)
                    print(lag, nowait, ready, block, out.decode().strip())
        check(verify() == rev and fixture(serial, fixed) == source and sha(exe.read_bytes()) == binary, "retirement")


if __name__ == "__main__":
    main()
