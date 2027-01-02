"""Link isolated TG input transforms with the fitted PP and victim paths."""
import fcntl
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
import signal_graph as recipe

VERIFY = CORE / "verify.cpp"
GEN = wide_render.GEN
HEADER = TG / "input_window.hpp"
DOT = TG / "tg_transform.hpp"
PASS = TG / "input_service.inc"
TARGET = HERE.parent / "row_int/engine_device.cpp"
SOURCES = {TARGET: "c2198ff26721e9fafa775bf7d1fdbf89860d462b76c2deab141226adcd3b4c3b"}
FILES = tuple(dict.fromkeys(control.build.FILES + control.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, control.__file__, HEADER, DOT, PASS, recipe.__file__,
        *(TG / n for n in recipe.FILES), TARGET, TG / "draft_projection.py",
        TG / "draft_projection.cpp", TG / "draft_split.hpp",
    )
)))


def include(src):
    dpct = "#include <dpct/dpct.hpp>"
    return edit(src, dpct, dpct + f'\n#include "{HEADER}"')


def entry():
    src = control.build.mix.late_entry()
    owner = """        strata::core::Verifier ver;
        strata::core::VerifyHits vh;
        int32_t* usage_dev_srv = nullptr;"""
    src = edit(src, owner, "        row_tg::input_trial::Audit input_audit(*main_stream);\n" + owner)
    hook = "                    row_tg::MirrorWindow tg_scope(tg_victims.window(host_res.data()), T);"
    src = edit(src, hook, hook + """
                    row_tg::input_trial::Window activation(T, use_lease, input_audit);""")
    finish = "                    tg_scope.complete();"
    # Diagnostic-only full vocabulary capture for a 50-window request.
    # The production path never supplies this descriptor.
    src = edit(src, "(row_logit_count+=T)>48", "(row_logit_count+=T)>256")
    return include(edit(src, finish, finish + "\n                    activation.complete(*ver.stream());"))


def verifier():
    path = BASE / VERIFY.name
    check(digest(path) == "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a",
          "serial verifier")
    src = path.read_text()
    key = "ar_off_ ? exec_nr_[T] : exec_[T]"
    check(src.count(key) == 2, "TG graph cache and launch")
    src = src.replace(key, "(ar_off_ || row_tg::input_trial::current) ? exec_nr_[T] : exec_[T]")
    # exec_nr_ is otherwise only reachable on an all-resident worker.
    # Reject that worker before selecting either slot, including PP.
    old = "    if (!capture(T, err) || !capture_commit(err)) return false;"
    src = edit(src, old, r"""    if (row_tg::input_trial::setting() >= 0 &&
        (all_resident_ || ar_off_ || ep_on() || batch_rec_ || device_plan_ ||
         g_stepped || verify_eager_on() || split_ || lb_ != 0 || le_ != 40 ||
         max_blocks_ != 262146 || !row_engine::active() || g.n_embd != 2048 ||
         sh_stream_on() || g_qfuse() || g_qdedup() || b60_gr_q8_requested() ||
         !std::getenv("STRATA_ROW_SKIP_Q8") || !xq_ || !sh_xq_ || xq_ == sh_xq_)) {
        err = "unsupported serial verifier for TG input";
        return false;
    }
""" + old)
    prefix, tail = src.split("bool Verifier::capture(int T,", 1)
    end = "    if (!ok || ce1 != 0) {"
    tail = edit(tail, end, r"""    if (ok && ce == 0 && ce1 == 0) {
        if (auto *tg = row_tg::input_trial::current) {
            if (tg->calls != 80 || tg->width != T) {
                delete graph;
                err = "TG input capture coverage";
                return false;
            }
            std::fprintf(stderr, "ROWTGINPUT %d %d %d %d\n", T, tg->mode, tg->mask, tg->calls);
        } else if (row_tg::input_trial::setting() >= 0) {
            std::fprintf(stderr, "ROWBASEINPUT %d\n", T);
        }
    }
""" + end)
    return include(prefix + "bool Verifier::capture(int T," + tail)


def kernels():
    source = f'#include "{HEADER}"\n#include "{DOT}"\n' + TARGET.read_text()
    entry = "void grouped(sycl::queue& q,int layer,int n,const unsigned long long* gp,const int* gs,"
    source = edit(source, entry, f'#include "{PASS}"\n' + entry)
    marker = "    const bool compact=overlay_layout().compact(layer);"
    return edit(source, marker, marker + r"""
    if(auto* w=row_tg::input_trial::current) {
        if(compact || reporting()!=1 || decode_words()!=2 || std::getenv("STRATA_ROW_SHORT") ||
           std::getenv("STRATA_ROW_EMPTY") || !b || !mem.x || !mem.hit)
            throw std::logic_error("unsupported TG input path");
        w->issue(layer,n,staged,&q,mem.x);
        if(!staged && w->mask) {
            tg_input_service(*w,q,layer,n,plan,x,mem,b->signs,out,b->status);
            return;
        }
    }
""")


def units():
    return ((GEN, entry), (VERIFY, verifier), (TARGET, kernels))


def validate():
    check(recipe.BUILD == BUILD and recipe.LOCK == LOCK, "one frozen build")
    unit.validate(FILES)
    pp_link.inputs()
    control.build.bases()
    for path, expected in SOURCES.items():
        check(digest(path) == expected, str(path))
    flags, _, link = recipe.inputs()
    return flags, link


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
    work = Path(tempfile.mkdtemp(prefix="strata-row-inputverify-"))
    print(sys.argv[1], work, flush=True)
    images = {}
    for source, emit in units():
        if source == TARGET:
            # The original helper is built with the PREFILL command prefix.
            args = flags
        else:
            (line,) = [s for s in lines if s.endswith(" -c " + str(source))]
            compile_args = shlex.split(line)
            args = compile_args[:compile_args.index("-MD")]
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
    # CPU pool and prefill use the same objects as the fitted control.
    replay = {p: old / p.with_suffix(".o").name for p, _ in control.build.units() if p != GEN}
    active = dict(replay)
    active.update({p: v[0] for p, v in images.items()})
    original = sources()
    objects = [BASE / "engine_host.o", active[TARGET], BASE / "sweep.o"]
    objects.extend(active.get(p, BASE / (p.stem + ".o")) for p in original)
    objects.extend(p for src, p in active.items() if src not in original and src != TARGET)
    check(GEN in original and VERIFY in original and TARGET not in original
          and BASE / "engine_device.o" not in objects and set(active.values()) <= set(objects) and len(set(objects)) == len(objects)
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
