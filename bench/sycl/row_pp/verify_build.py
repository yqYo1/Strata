"""Build the isolated serial TG attention graph against the exact replay worker."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TG = HERE.parent / "row_tg"
sys.path.insert(0, str(HERE))
import rebuild_proof as control
from rebuild_build import LOCK, ROOT, check, edit, pp_link, unit, wide_render
from pp_link import BASE, BUILD, CORE, command, digest, env, manifest, sources

sys.path.insert(0, str(TG))
import qsa_graph as graph

VERIFY = CORE / "verify.cpp"
GEN = wide_render.GEN
HEADER = TG / "verify_attention.hpp"
IMPL = TG / "verify_attention.inc"
PIN = "1c7a969f08e58fa0f2b67b4a8bcfaf4a69beb8fc2389b2fa6adb3798791ea540"
FILES = tuple(dict.fromkeys(control.build.FILES + control.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, control.__file__, HEADER, IMPL, graph.__file__, TG / "qsa_graph.cpp",
        TG / "draft_projection.py", TG / "draft_projection.cpp", TG / "draft_split.hpp",
    )
)))


def entry():
    src = control.build.mix.late_entry()
    hook = "                    row_tg::MirrorWindow tg_scope(tg_victims.window(host_res.data()), T);"
    src = edit(src, hook, hook + """
                    row_tg::attention::Window tg_attention(T, use_lease);""")
    return f'#include "{HEADER}"\n' + src


def verifier():
    path = BASE / VERIFY.name
    check(digest(path) == "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a",
          "serial verifier")
    src = path.read_text()
    key = "ar_off_ ? exec_nr_[T] : exec_[T]"
    check(src.count(key) == 2, "TG graph cache and launch")
    src = src.replace(key, "(ar_off_ || row_tg::attention::current) ? exec_nr_[T] : exec_[T]")
    # exec_nr_ is otherwise only reachable on an all-resident worker.
    # Reject that worker before selecting either slot, including PP.
    old = "    if (!capture(T, err) || !capture_commit(err)) return false;"
    src = edit(src, old, r"""    if (row_tg::attention::setting() >= 0 &&
        (all_resident_ || ar_off_ || ep_on() || batch_rec_ || device_plan_ ||
         g_stepped || verify_eager_on() || split_ || lb_ != 0 || le_ != 40 ||
         max_blocks_ != 262146 || !row_engine::active())) {
        err = "unsupported serial verifier for TG attention";
        return false;
    }
""" + old)
    call = "qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools,"
    src = edit(src, call, """(row_tg::attention::current ? row_tg::attention::enqueue :
                                      strata::kernels::qsa_decode_attn_batch)(qcur_ + tb * NH * HD, pools,""")
    prefix, tail = src.split("bool Verifier::capture(int T,", 1)
    end = "    if (!ok || ce1 != 0) {"
    tail = edit(tail, end, r"""    if (ok && ce == 0 && ce1 == 0) {
        if (auto *tg = row_tg::attention::current) {
            if (!tg->valid || tg->count != 10 || tg->width != T) {
                delete graph;
                err = "TG QSA capture coverage";
                return false;
            }
            std::fprintf(stderr, "ROWTGQSA %d %d %d %d\n", T, tg->mode, tg->mask(), tg->count);
        } else if (row_tg::attention::setting() >= 0) {
            std::fprintf(stderr, "ROWBASEQSA %d\n", T);
        }
    }
""" + end)
    return f'#include "{HEADER}"\n' + prefix + "bool Verifier::capture(int T," + tail


def kernels():
    generated = graph.reference()
    check(sha256(generated.encode()).hexdigest() == PIN, "exact component source")
    return """#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/geometry.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include <cfloat>
#include <cmath>
""" + f'#include "{HEADER}"\n' + generated + IMPL.read_text()


def units():
    return ((GEN, entry), (VERIFY, verifier), (graph.SOURCE / graph.QSA, kernels))


def validate():
    check(graph.BUILD == BUILD and graph.LOCK == LOCK, "one frozen build")
    unit.validate(FILES)
    pp_link.inputs()
    control.build.bases()
    return graph.inputs()


def identity(work, revision, products, *, render_all):
    check(work != pp_link.CAPACITY and len(products) == 7 and set(products) ==
          {"strata"} | {p.name for p, _ in units()} | {p.with_suffix(".o").name for p, _ in units()},
          "TG verifier products")
    for name in FILES:
        check((ROOT / name).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + name), name)
    unit.identity(work, revision, products, FILES)
    if render_all:
        validate()
        for p, emit in units():
            check((work / p.name).read_text() == emit(), p.name)


def build():
    flags, link = validate()
    control.guard(full=True)
    old = control.work()
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    environment = env()
    work = Path(tempfile.mkdtemp(prefix="strata-row-attention-"))
    print(sys.argv[1], work, flush=True)
    images = {}
    for source, emit in units():
        (recipe,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(source))]
        args = recipe[:recipe.index("-MD")]
        if source.name == "qsa_decode_attn.dp.cpp":
            check(args == flags, "device options")
        src = work / source.name
        obj = src.with_suffix(".o")
        src.write_text(emit())
        check(src.read_text() == emit(), source.name)
        print(command(args + ["-iquote", source.parent, "-c", src, "-o", obj],
                      BUILD, environment, 900), flush=True)
        images[source] = (obj, digest(obj))

    def recheck():
        check(validate() == (flags, link), "TG settings")
        control.guard(full=True)
        for source, emit in units():
            obj, sha = images[source]
            check((work / source.name).read_text() == emit() and digest(obj) == sha, source.name)

    recheck()
    # Replicate the ordered PP/host substitutions of rebuild_build. The
    # new vector TU contains no replacement for the linked PP kernel.
    replay = {p: old / p.with_suffix(".o").name for p, _ in control.build.units() if p != GEN}
    active = dict(replay)
    active.update({p: v[0] for p, v in images.items()})
    original = sources()
    objects = [BASE / name for name in ("engine_host.o", "engine_device.o", "sweep.o")]
    objects.extend(active.get(p, BASE / (p.stem + ".o")) for p in original)
    objects.extend(p for src, p in active.items() if src not in original)
    check(GEN in original and VERIFY in original and graph.SOURCE / graph.QSA not in original
          and set(active.values()) <= set(objects) and len(set(objects)) == len(objects)
          and len(replay) == 5 and len(images) == 3, "TG substitutions")
    args = link.copy()
    args.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    check(args[args.index("-o") + 1] == "strata" and args.count("libstrata_engine.a") == 2,
          "G25 link")
    args[args.index("-o") + 1] = work / "strata"
    where = args.index("libstrata_engine.a")
    print(command(args[:where] + objects + args[where:], BUILD, environment, 900), flush=True)
    recheck()
    verified = manifest(work)
    identity(work, sys.argv[1], verified, render_all=True)
    print(json.dumps(verified), flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
