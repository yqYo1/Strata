"""Build one independent specialization on the pinned G25 dual-format comparator."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"lut_probe"))
import live_mixed as live
from run import ROOT, LOCK, check, command, digest, git, env
from engine import CORE, BUILD, sources, manifest

BASE=Path(os.environ["STRATA_ROW_DUAL"]).resolve(strict=True)


def validate(paths):
    live.verify(BASE)
    for path in paths:
        check((ROOT/path).read_bytes()==git(ROOT,"show",sys.argv[1]+":"+path),path)


def identity(work,revision,products,paths):
    check(work!=BASE and revision and products,"unbound specialization")
    git(ROOT,"merge-base","--is-ancestor",revision,sys.argv[1])
    git(ROOT,"diff","--exit-code",revision,sys.argv[1],"--",*paths)
    check(manifest(work)==products,"specialization identity")


def relink(unit,render,prefix,*,options=(),binary="strata"):
    source=render()
    work=Path(tempfile.mkdtemp(prefix=prefix))
    print(sys.argv[1],work,flush=True)
    lines=subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],
                                  cwd=BUILD,text=True).splitlines()
    flags,=[shlex.split(line) for line in lines if line.endswith(" -c "+str(unit))]
    src=work/unit.name
    obj=work/(unit.stem+".o")
    src.write_text(source)
    environment=env()
    check(src.read_text()==render(),"rendered unit")
    print(command(flags[:flags.index("-MD")]+["-iquote",unit.parent,*options,"-o",obj,"-c",src],
                  BUILD,environment,900),flush=True)
    sha=digest(obj)
    link=shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","single-unit link")
    link[link.index("-o")+1]=work/binary
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at=link.index("libstrata_engine.a")
    objects=[BASE/x for x in ("engine_host.o","engine_device.o","sweep.o")]
    objects.extend(obj if p==unit else BASE/(p.stem+".o") for p in sources())
    check(objects.count(obj)==1 and src.read_text()==render() and sha==digest(obj),"single-unit inputs")
    print(command(link[:at]+objects+link[at:],BUILD,environment,900),flush=True)
    check(src.read_text()==render() and sha==digest(obj),"single-unit input drift")
    print(json.dumps(manifest(work)),flush=True)



if __name__=="__main__":
    # Check the selected worker in isolation before retiring the old inputs.
    import fcntl
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(live.context.route.WORK==BASE, "observer must be the selected worker")
        validate([str(Path(__file__).resolve().relative_to(ROOT))])
        args,child=live.options(BASE,live.packed.ORIGINAL,False,True)
        check(args[0]==BASE/"strata" and child["STRATA_ROW_OVERLAY"]==str(live.packed.ORIGINAL),
              "control launcher")
        print("selected worker inputs verified",BASE,digest(args[0]),flush=True)
