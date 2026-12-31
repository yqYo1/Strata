"""Build one PP kernel against the public serial generator and exact dual-format objects."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import dual_http as public
from dual_unit import BASE, BUILD, CORE, ROOT, check, command, digest, env, manifest, sources

CAPACITY = Path(os.environ["STRATA_ROW_CAPACITY"]).resolve(strict=True)
QSA = CORE.parent / "kernels/cuda/qsa_prompt_attn_esimd.dp.cpp"
FILES = public.build.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (__file__, public.__file__, public.live.__file__)
)


def inputs():
    public.verify(CAPACITY)
    check(
        CAPACITY != BASE and os.environ.get("STRATA_ROW_LINK_OBJECTS") == "1",
        "link the capacity worker, not the older generator",
    )
    check(os.environ["STRATA_ROW_DUAL"] == os.environ["STRATA_ROW_OBSERVER"], "unexpected observer base")


def relink(render, prefix, *, sweep_header=None, prefill_view=None, entry_render=None, decode_units=()):
    check(not (sweep_header and prefill_view) or entry_render, "pair the sweep and its PP entry")
    check(not entry_render or sweep_header or prefill_view, "entry requires a paired PP source")
    inputs()
    source = render()
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    from engine import PREFILL

    unit = PREFILL if sweep_header else QSA
    (flags,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(unit))]
    link = shlex.split(lines[-1])[2:-2]
    check(
        link[link.index("-o") + 1] == "strata" and link.count("libstrata_engine.a") == 2, "G25 executable"
    )
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    where = link.index("libstrata_engine.a")
    work = Path(tempfile.mkdtemp(prefix=prefix))
    print(sys.argv[1], work, flush=True)
    if sweep_header:
        src = work / "sweep.cpp"
        header = work / "late_prefill.hpp"
        header.write_text(sweep_header())
        pp = Path(__file__).resolve().parent
        extra = [
            "-ffp-contract=off",
            "-idirafter",
            ROOT / "include",
            "-iquote",
            pp,
            "-iquote",
            pp.parent / "row_int",
            "-iquote",
            ROOT / "include/strata/sycl",
        ]
    else:
        src = work / QSA.name
        extra = ["-iquote", QSA.parent]
    src.write_text(source)
    obj = work / (src.stem + ".o")
    if prefill_view:
        pp_src = work / PREFILL.name
        pp_obj = work / (PREFILL.stem + ".o")
        check(pp_src != src and pp_obj != obj, "distinct PP units")
        pp_src.write_text(prefill_view())
        (pp_flags,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(PREFILL))]
    link[link.index("-o") + 1] = work / "strata"
    gen = CAPACITY / "generate.o"
    if entry_render:
        gen_src = work / public.build.GEN.name
        gen_src.write_text(entry_render())
        gen = work / "generate.o"
        (gen_flags,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(public.build.GEN))]
    # Also allow the host drafter for PP history replay. Host and device
    # drafter units have distinct filenames and original compiler recipes.
    images = {}
    for path, emit in decode_units:
        check(path in (CORE / "expert_source.cpp", CORE / "dflash2.cpp", QSA.with_name("dflash2.dp.cpp"))
              and path not in images and entry_render and prefill_view, "serial worker unit")
        rendered = work / path.name
        rendered.write_text(emit())
        (recipe,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(path))]
        images[path] = rendered, rendered.with_suffix(".o"), emit, recipe
    objects = [BASE / name for name in ("engine_host.o", "engine_device.o", "sweep.o")]
    if sweep_header:
        objects[2] = obj
    original = sources()
    for path in original:
        objects.append(
            images[path][1]
            if path in images
            else pp_obj
            if prefill_view and path == PREFILL
            else obj
            if not sweep_header and path == QSA
            else gen
            if path == public.build.GEN
            else BASE / (path.stem + ".o")
        )
    objects.extend(images[path][1] for path in images if path not in original)
    check(all(objects.count(v[1]) == 1 for v in images.values()), "serial worker objects")
    check(
        objects.count(obj) == objects.count(gen) == 1 and len(set(objects)) == len(objects),
        "single PP substitution",
    )
    check(not prefill_view or objects.count(pp_obj) == 1, "PP queue owner substitution")
    environment = env()

    compiled = {}

    def check_source():
        for path, (rendered, output, emit, _) in images.items():
            check(rendered.read_text() == emit(), path.name)
            if path in compiled:
                check(digest(output) == compiled[path], output.name)
        check(
            src.read_text() == render() and (not sweep_header or header.read_text() == sweep_header()),
            "PP compile source",
        )
        check(not prefill_view or pp_src.read_text() == prefill_view(), "PP caller source")
        check(not entry_render or gen_src.read_text() == entry_render(), "short trace generator")

    check_source()
    for path, (rendered, output, _, recipe) in images.items():
        print(command(recipe[:recipe.index("-MD")] +
                      ["-iquote", path.parent, "-o", output, "-c", rendered],
                      BUILD, environment, 900), flush=True)
        compiled[path] = digest(output)
        check_source()
    if entry_render:
        print(
            command(
                gen_flags[: gen_flags.index("-MD")]
                + ["-iquote", public.build.GEN.parent, "-o", gen, "-c", gen_src],
                BUILD,
                environment,
                900,
            ),
            flush=True,
        )
        gen_sha = digest(gen)
        check_source()
    if prefill_view:
        print(
            command(
                pp_flags[: pp_flags.index("-MD")] + ["-iquote", PREFILL.parent, "-o", pp_obj, "-c", pp_src],
                BUILD,
                environment,
                900,
            ),
            flush=True,
        )
        pp_sha = digest(pp_obj)
        check_source()
    print(
        command(flags[: flags.index("-MD")] + extra + ["-o", obj, "-c", src], BUILD, environment, 900),
        flush=True,
    )
    sha = digest(obj)

    def verify():
        inputs()
        check_source()
        check(not entry_render or digest(gen) == gen_sha, "short generator object")
        check(obj.is_file() and digest(obj) == sha, "PP inputs")
        check(not prefill_view or digest(pp_obj) == pp_sha, "PP caller object")

    verify()
    print(command(link[:where] + objects + link[where:], BUILD, environment, 900), flush=True)
    verify()
    print(json.dumps(manifest(work)), flush=True)
