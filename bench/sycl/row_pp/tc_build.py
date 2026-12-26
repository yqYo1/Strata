"""Recompile the PP planner and layer loop against the selected BCS build."""
import json
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile

from capture import BUILD, check, command, env


def render(route):
    sources = {path.name: (path, text) for path, text in route.sources().items()}
    result = {}
    for name, changes in {
        "generate.cpp": [
            ("lm_tc!=4096 || lm_w!=32768 || tokens!=32768",
             "lm_tc!=4096 || lm_w!=16384 || tokens!=32764", 1),
        ],
        "prefill.cpp": [
            # Match both 2048-wide slices, including the final 2044-row tail.
            ('T==4096 && std::getenv("STRATA_ROW_MATCH_GEMM")',
             'T>2048 && T<=4096 && std::getenv("STRATA_ROW_MATCH_GEMM")', 2),
            ("m.lo+r*LR,2048,sd", "m.lo+r*LR,std::min<int64_t>(2048,T-r),sd", 1),
            ("m.logits+r*NE,2048,", "m.logits+r*NE,std::min<int64_t>(2048,T-r),", 1),
            ('T==4096 && std::getenv("STRATA_ROW_MATCH_PLE")',
             'T>2048 && T<=4096 && std::getenv("STRATA_ROW_MATCH_PLE")', 1),
            ("match_ple && SB<1910", "match_ple && SB<2048", 1),
            ("std::min<int64_t>(1910,2048-s0%2048)", "std::min<int64_t>(2048,T-s0)", 1),
            # Existing full row tracing requires multiples of 2048.
            ('if (std::getenv("STRATA_ROW_TRACE_CHUNKS"))\n                                std::fprintf(stderr,"ROWSB',
             'if (std::getenv("STRATA_ROW_PP_PARTITIONS"))\n                                std::fprintf(stderr,"ROWSB', 1),
        ],
    }.items():
        path, text = sources[name]
        for old, new, count in changes:
            check(text.count(old)==count, (name, old))
            text = text.replace(old, new)
        result[path] = text
    return result


def guard(service):
    path = Path(__file__).resolve()
    rel = str(path.relative_to(service.ROOT))
    check(service.git(service.ROOT, "show", sys.argv[1]+":"+rel)==path.read_bytes(), rel)
    service.verify()


def build(service):
    guard(service)
    route = service.route
    rendered = render(route)
    mode = os.environ["STRATA_ROW_TC_BUILD"]
    if mode=="check":
        args, _ = service.options()
        check(args[0]==Path(service.BCS)/"strata", "selected reference")
        print("TC reference", args[0], [p.name for p in rendered], flush=True)
        return
    check(mode=="build", "TC mode")
    work = Path(tempfile.mkdtemp(prefix="strata-row-tc-"))
    print(sys.argv[1], work, flush=True)
    lines = subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],
                                    cwd=BUILD, text=True).splitlines()
    environment = env()
    for path, text in rendered.items():
        flags, = [shlex.split(s) for s in lines if s.endswith(" -c "+str(path))]
        src = work/path.name
        src.write_text(text)
        command(flags[:flags.index("-MD")]+["-iquote",path.parent,"-o",src.with_suffix(".o"),"-c",src],
                BUILD,environment,900)
        print("compiled", path.name, flush=True)
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata", "link")
    link[link.index("-o")+1] = work/"strata"
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    objects = [route.WORK/"engine_host.o", route.WORK/"engine_device.o", Path(service.BCS)/"sweep.o"]
    objects.extend((work if p in rendered else route.WORK)/(p.stem+".o") for p in route.sources())
    for phase in ("link","finish"):
        guard(service)
        for path, text in render(route).items():
            check((work/path.name).read_text()==text, path)
        if phase=="link":
            command(link[:at]+objects+link[at:], BUILD, environment, 900)
    print(json.dumps(route.manifest(work)), flush=True)
