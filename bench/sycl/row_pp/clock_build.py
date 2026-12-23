"""Build only the G25 row-v1 layer-major PP translation unit and relink."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import row_service as service
from row_service import ROOT, route, git, check
from capture import BUILD, LOCK, PREFILL, command, env
import fcntl


def render():
    text = route.sources()[PREFILL]
    def inject(anchor, code, before=False):
        nonlocal text
        check(text.count(anchor)==1,anchor)
        text=text.replace(anchor,(code+"\n"+anchor) if before else (anchor+"\n"+code))

    inject('#include <sycl/sycl.hpp>', '#include <ctime>\n#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>\n'
           + (HERE/"queue_clock.inc").read_text())
    inject("using RowClock = row_prefill_trial::PromptClock;", """
        using QC = row_prefill_trial::QueueClock;
        QC qc(*m.cs);
        if (qc.on && (!row_trial || probe || copy_events || kv_prefetch || cs!=m.cs ||
            L!=40 || T_c!=2048 || std::getenv("STRATA_ROW_SPANS") ||
            std::getenv("STRATA_ROW_CLOCK") || std::getenv("STRATA_ROW_CHECK_COPY")))
            throw std::runtime_error("PP clock route");""")
    inject("auto lm_experts = [&](int64_t l) -> bool {","            qc.host(QC::route_copy);")
    old="                !restore.queues.compute_ready()) {"
    check(text.count(old)==1 and text.count("!restore.queues.compute_ready()")==2,"queue waits")
    text=text.replace(old,"                ([&]{ qc.mark(QC::routing); qc.host(QC::route_wait); return !restore.queues.compute_ready(); })()) {",1)
    inject("// The routing wait also completed all input copies on cs.","            qc.host(QC::sort);")
    start="                row_prefill_trial::begin(*row_trial, int(l), m.lm.x_ffn_h);"
    inject(start,"                qc.mark(QC::gap); qc.host(QC::upload);",True)
    inject(start,"                qc.mark(QC::transfer); qc.host(QC::groups);")
    for name,phase in [("mix","dense"),("gd_out","gdn"),("shared","shared"),("experts","moe")]:
        inject("if (row_clock) row_clock->mark(RowClock::"+name+");","                qc.mark(QC::"+phase+");")
    inject("if (!lm_experts(l)) return false;","            qc.host(QC::submit);")
    inject("if (row_clock) row_clock->edge();","            qc.mark(QC::dense);")
    inject("if (row_clock) row_clock->mark(RowClock::other);\n                        for (int64_t q0",
           "                        qc.mark(QC::qsa_setup);",True)
    inject("if (row_clock) row_clock->mark(RowClock::select);\n                        }",
           "                        qc.mark(QC::index);")
    inject("if (row_clock) row_clock->mark(RowClock::attention);","                        qc.mark(QC::attention);")
    inject("        if (!restore.queues.sweep_ready()) {","        qc.host(QC::drain);",True)
    inject("if (row_trial) row_prefill_trial::finish(*row_trial);","        qc.finish(int(W_mw));")
    return text


def inputs():
    service.verify()
    check(service.BRIDGE and service.ARENA=="replay" and service.REPLAY_WIDTH=="16384", "PP context")
    for p in (HERE/"queue_clock.inc", Path(__file__)):
        check(git(ROOT,"show",sys.argv[1]+":"+str(p.relative_to(ROOT)))==p.read_bytes(),p)


def build():
    inputs()
    work=Path(tempfile.mkdtemp(prefix="strata-row-clock-"))
    print(sys.argv[1],work,flush=True)
    src=work/"prefill.cpp"
    src.write_text(render())
    lines=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    flags,=[shlex.split(line) for line in lines if line.endswith(" -c "+str(PREFILL))]
    environment=env()
    command(flags[:flags.index("-MD")]+["-iquote",PREFILL.parent,"-o",work/"prefill.o","-c",src],
            BUILD,environment,900)
    link=shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link")
    link[link.index("-o")+1]=work/"strata"
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at=link.index("libstrata_engine.a")
    objects=[route.WORK/"engine_host.o",route.WORK/"engine_device.o",Path(service.BRIDGE)/"sweep.o"]
    objects.extend((work if p==PREFILL else route.WORK)/(p.stem+".o") for p in route.sources())
    check(objects.count(work/"prefill.o")==1,"PP replacement")
    inputs()
    check(src.read_text()==render(),"PP source")
    command(link[:at]+objects+link[at:],BUILD,environment,900)
    inputs()
    check(src.read_text()==render(),"PP input drift")
    print(route.manifest(work),flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        build()
