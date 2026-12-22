"""Build an isolated prefill observer against the retained G25 objects."""
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import HERE, LOCK, check, command, digest, env, git, guard

HOME = Path.home()
PANEL = HOME / "ghq/github.com/yqYo1/Strata/.worktree/q4-df2-panel"
REV = "3bdbaf001ba7126efbdd9a18c5f4585909ea9907"
SOURCE = HOME / "ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel"
STATE = HOME / ".local/state/strata-sycl/qwen4-arc-0178-opt-panel"
BUILD = STATE / "build"
PREFILL = SOURCE / "engine/sycl/src/prefill/prefill.cpp"
PROBE = r"""
            if (l == 10 || l == 24 || l == 31) {
                const char* root = std::getenv("STRATA_ROW_CAPTURE");
                if (!root || W_mw != 32768 || K != 8 || N != 2048 || NEr != 256)
                    throw std::runtime_error("unexpected capture scope");
                std::vector<uint16_t> input(size_t(W_mw)*N);
                m.cs->memcpy(input.data(),m.lm.x_ffn_h,input.size()*2).wait_and_throw();
                std::string name = std::string(root)+"/layer"+std::to_string(l);
                auto f = std::fopen(name.c_str(),"wbx");
                if (!f) throw std::runtime_error("capture open");
                bool ok = std::fwrite(input.data(),2,input.size(),f)==input.size() &&
                          std::fwrite(m.lm.ids_host,4,rows,f)==size_t(rows) &&
                          std::fwrite(m.lm.w_host,4,rows,f)==size_t(rows);
                if (std::fclose(f) || !ok) throw std::runtime_error("capture write");
            }
"""


def inputs():
    guard(overlay=True)
    check(git(PANEL,"rev-parse","HEAD").decode().strip()==REV and not git(PANEL,"status","--porcelain"),"panel")
    sys.path.insert(0,str(PANEL/"tools/sycl"))
    from qwen4_dflash2_check import admit, NATIVE
    admit(STATE)
    check(git(SOURCE,"rev-parse","HEAD").decode().strip()==NATIVE and
          not git(SOURCE,"ls-files","--others"),"source")
    diff = git(SOURCE,"diff","--no-ext-diff","--binary","HEAD")
    check(hashlib.sha256(diff).hexdigest()==(STATE/"src-diff.sha256").read_text().strip(),"applied patches")
    subprocess.run(["/usr/bin/sha256sum","-c","--quiet",HERE/"capture.sha256"],cwd=BUILD,check=True)


def rendered():
    anchor = "            if (on_routes) on_routes(l, m.lm.ids_host, rows);"
    original = PREFILL.read_text()
    check(original.count(anchor)==1,"observer location")
    return original.replace(anchor,PROBE+anchor)


SWEEP = r"""
            if (row_trial) {
                if (max_exp_rows != 8192 || T_c != 2048 || ledger || probe || projections)
                    throw std::runtime_error("unsupported row trial layout");
                row_prefill_trial::begin(*row_trial, int(l), m.lm.x_ffn_h);
                for (const auto& gp : grps) {
                    int ids[16], sizes[16];
                    if (gp.j1 - gp.j0 > 16) throw std::runtime_error("group overflow");
                    for (size_t i = gp.j0; i < gp.j1; ++i) {
                        ids[i - gp.j0] = slices[i].e;
                        sizes[i - gp.j0] = slices[i].nr;
                    }
                    row_prefill_trial::group(*row_trial, gp.r0, gp.nr, int(gp.j1 - gp.j0), ids, sizes,
                        m.lm.row_tok_host + gp.r0, m.lm.row_w_host + gp.r0,
                        m.lm.dev_tok, m.lm.dev_w, m.Dm, m.lm.moe_acc);
                    core::progress_beat();
                }
                return true;
            }
"""


def sweep_source():
    source = PREFILL.read_text()
    anchors = [
        ("#include <sycl/sycl.hpp>", '#include "' + str(HERE/"sweep.hpp") + '"', False),
        ("struct Prefill::Impl {", "    row_prefill_trial::Resident row_resident;", False),
        ("    m.T = chunk; m.cs = strata::q_of(stream); m.stats = &stats_;",
         "    m.row_resident = row_prefill_trial::preload(*m.cs);", False),
        ("        const int64_t W_mw = std::min(W_cap, n - mw_off);",
         "        auto row_trial = row_prefill_trial::open(*cs, m.row_resident, W_mw, L, N, K, NEr);", False),
        ("            const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;", SWEEP, True),
        ("        if (ledger) ledger->report();", "        if (row_trial) row_prefill_trial::finish(*row_trial);", True)
    ]
    for anchor, insertion, before in anchors:
        line = "\n"+anchor+"\n"
        check(source.count(line)==1,anchor)
        source = source.replace(line, "\n"+insertion+line if before else line+insertion+"\n")
    return source


def build(sweep=False):
    inputs()
    if sweep:
        from prefill_overlap import inputs as copy_inputs
        copy_inputs()
    work = Path(tempfile.mkdtemp(prefix="strata-row-capture-"))
    print(work,flush=True)
    source = work/"prefill.cpp"
    render = sweep_source if sweep else rendered
    source.write_text(render())
    commands = subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    compile_line, = [s for s in commands if s.endswith(" -c "+str(PREFILL))]
    archive, = [s for s in commands if "/usr/bin/ar qc libstrata_prefill.a " in s]
    link = shlex.split(commands[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link")
    flags = shlex.split(compile_line)
    obj = work/"prefill.cpp.o"
    library = work/"libstrata_prefill.a"
    exe = work/"strata"
    members = shlex.split(archive.split(" qc libstrata_prefill.a ")[1].split(" &&")[0])
    old = flags[flags.index("-o")+1]
    check(members.count(old)==1 and link.count(library.name)==1,"object")
    members[members.index(old)] = obj
    link[link.index(library.name)] = library
    link[link.index("-o")+1] = exe
    environment=env()
    products = [source,obj,library,exe]
    if sweep:
        extra = work/"sweep.o"
        command(flags[:flags.index("-MD")]+["-ffp-contract=off","-idirafter",str(HERE.parents[2]/"include"),
                                            "-o",extra,"-c",HERE/"sweep.cpp"],
                BUILD,environment,900)
        members.append(extra)
        products.append(extra)
        print("sweep compiled",flush=True)
    for args in [flags[:flags.index("-MD")]+["-iquote",PREFILL.parent,"-o",obj,"-c",source],
                 ["/usr/bin/ar","qc",library,*members],["/usr/bin/ranlib",library],link]:
        command(args,BUILD,environment,900)
        print(args[0],"done",flush=True)
    inputs()
    if sweep:
        copy_inputs()
    check(source.read_text()==render(),"render")
    print(json.dumps({p.name:[p.stat().st_size,digest(p)] for p in products}),flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import os
        build(os.environ.get("STRATA_ROW_BUILD")=="sweep")
