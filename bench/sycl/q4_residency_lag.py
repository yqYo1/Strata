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


def fixture():
    s = SRC.read_text()
    flags = s[s.index("bool adapt_nowait()"):s.index("/// --adapt-async: one background")]
    gate = s[s.index("if (wait) adapt_ev->wait_and_throw();"):s.index("            if (obs) {", s.index("if (wait) adapt_ev->wait_and_throw();"))]
    decision = s[s.index("if (adapt_nowait()) apply_pending(false);"):s.index("if (exchange_timing) exchange.apply.add")]
    return ("""
#include <algorithm>
#include <cstdlib>
#include <vector>
#include <cstdio>
namespace sycl::info {
    namespace event { struct command_execution_status {}; }
    enum class event_command_status { pending, complete };
}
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
    source = fixture()
    with tempfile.TemporaryDirectory(prefix="q4-lag-") as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(["/usr/bin/g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe],
                       input=source, env=ENV, check=True, timeout=30)
        binary = sha(exe.read_bytes())
        print(rev, sha(source), exe.stat().st_size, binary)
        for lag, nowait in [(1, 0), (2, 0), (1, 1)]:
            env = dict(ENV, STRATA_ADAPT_LAG=str(lag), STRATA_ADAPT_NOWAIT=str(nowait))
            for ready in range(2):
                for block in range(2):
                    check(verify() == rev and sha(exe.read_bytes()) == binary, "changed")
                    out = subprocess.check_output([exe, str(ready), str(block)], env=env, timeout=5)
                    stale = not block and (lag == 2 or (nowait and not ready))
                    check(out == (b"stale\n" if stale else b"published\n"), out)
                    print(lag, nowait, ready, block, out.decode().strip())
        check(verify() == rev and fixture() == source and sha(exe.read_bytes()) == binary, "retirement")


if __name__ == "__main__":
    main()
