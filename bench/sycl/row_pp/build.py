"""Rebuild the private PP sweep only, using the exact G25 arena objects."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import row_service as service
from row_service import ROOT, git, route, check
from capture import BUILD, LOCK, PREFILL, command, env


def inputs():
    rev=sys.argv[1]
    route.inputs()
    git(ROOT,"merge-base","--is-ancestor",service.ARENA_REV,rev)
    git(ROOT,"diff","--exit-code",service.ARENA_REV,rev,"--",
        "bench/sycl/row_int","include/strata/sycl","tools/sycl/qwen4_row_pack.py")
    for path in (HERE/"build.py",HERE/"bridge.inc",HERE/"spans.hpp",HERE.parent/"row_service.py",
                 HERE.parent/"row_context.py"):
        check(git(ROOT,"show",rev+":"+str(path.relative_to(ROOT)))==path.read_bytes(),path)
    check(route.manifest(route.WORK)==service.ARENA_PRODUCTS,"reference objects")
    for path,text in route.sources().items():
        check((route.WORK/path.name).read_text()==text,path)


def render():
    anchor="        int total_runs=0,peak=0;"
    original=(HERE.parent/"row_int/sweep.cpp").read_text()
    check(original.count(anchor)==1,"PP span entry")
    return '#include "spans.hpp"\n'+original.replace(anchor,'#include "bridge.inc"\n'+anchor)


def build():
    inputs()
    work=Path(tempfile.mkdtemp(prefix="strata-row-bridge-"))
    print(sys.argv[1],work,flush=True)
    lines=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    flags,=[shlex.split(line) for line in lines if line.endswith(" -c "+str(PREFILL))]
    src=work/"sweep.cpp"
    src.write_text(render())
    environment=env()
    command(flags[:flags.index("-MD")]+["-ffp-contract=off","-idirafter",ROOT/"include",
            "-iquote",HERE,"-iquote",HERE.parent/"row_int","-o",work/"sweep.o","-c",src],BUILD,environment,900)
    link=shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link")
    link[link.index("-o")+1]=work/"strata"
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at=link.index("libstrata_engine.a")
    objects=[route.WORK/"engine_host.o",route.WORK/"engine_device.o",work/"sweep.o"]
    objects.extend(route.WORK/(p.stem+".o") for p in route.sources())
    inputs()
    check(src.read_text()==render(),"sweep source")
    command(link[:at]+objects+link[at:],BUILD,environment,900)
    inputs()
    check(src.read_text()==render(),"sweep input drift")
    print(json.dumps(route.manifest(work)),flush=True)


if __name__=="__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        build()
