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
    marker = "auto ple_gather_lm = [&](int64_t c, int buf, std::string& e) -> bool {"
    check(text.count(marker) == 1 and text.count("return ple_gather_lm(") == 2, "PLE calls")
    return text.replace(marker, marker+"\n"+(HERE/"ple.inc").read_text())


def inputs():
    service.verify()
    check(service.BRIDGE and service.ARENA=="replay" and service.REPLAY_WIDTH=="16384", "PP context")
    for p in (HERE/"ple.inc", Path(__file__)):
        check(git(ROOT,"show",sys.argv[1]+":"+str(p.relative_to(ROOT)))==p.read_bytes(),p)


def build():
    inputs()
    work=Path(tempfile.mkdtemp(prefix="strata-row-ple-"))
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
