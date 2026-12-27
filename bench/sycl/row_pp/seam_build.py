"""Replace only the serial generator and layer-major PP units for the short PP localization."""

import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_link
import verified_generator
from pp_link import ROOT, BASE, BUILD, check, sources, env, manifest, digest, command
import seam_render
import suffix_build
from seam_render import GEN, PREFILL, MID, render
import dual_unit as unit
from run import LOCK

FILES = pp_link.FILES + tuple(
    str(p.resolve().relative_to(ROOT))
    for p in [
        Path(__file__),
        Path(verified_generator.__file__),
        Path(pp_link.__file__),
        Path(seam_render.__file__),
        Path(suffix_build.__file__),
        MID,
    ]
)


def validate():
    return render(verified_generator.contiguous_state(verified_generator.read(FILES)))


def identity(work, rev, products):
    unit.identity(work, rev, products, FILES)
    for path, text in validate().items():
        check((work / path.name).read_text() == text, "PP seam unit changed")


def build():
    inputs = validate()
    check(list(inputs) == [GEN, PREFILL] and set(inputs).issubset(sources()), "prompt units")
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o") + 1] == "strata" and link.count("libstrata_engine.a") == 2, "base link")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    flags = {}
    for path in inputs:
        (line,) = [line for line in lines if line.endswith(" -c " + str(path))]
        args = shlex.split(line)
        flags[path] = args[: args.index("-MD")] + ["-iquote", path.parent]
    environment = env()
    work = Path(tempfile.mkdtemp(prefix="strata-row-seam-"))
    print(sys.argv[1], work, flush=True)
    link[link.index("-o") + 1] = work / "strata"
    hashes = {}

    def guard():
        check(inputs == validate(), "PP generator drift")
        for path, sha in hashes.items():
            check(digest(path) == sha, ("file changed", path))

    for path, text in inputs.items():
        source = work / path.name
        obj = work / (path.stem + ".o")
        source.write_text(text)
        check(source.read_text() == text, "seam source")
        hashes[source] = digest(source)
        guard()
        print(command(flags[path] + ["-o", obj, "-c", source], BUILD, environment, 900), flush=True)
        hashes[obj] = digest(obj)
    objects = [BASE / n for n in ("engine_host.o", "engine_device.o", "sweep.o")]
    objects.extend((work if p in inputs else BASE) / (p.stem + ".o") for p in sources())
    check(
        sum(p.parent == work for p in objects) == 2 and len(objects) == len(set(objects)), "mixed link set"
    )
    guard()
    print(command(link[:at] + objects + link[at:], BUILD, environment, 900), flush=True)
    guard()
    print(json.dumps(manifest(work)), flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        suffix_build.label_reader_check()
        build()
