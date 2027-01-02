"""Compare a bounded CPU worker rest during the serial TG draft."""
import fcntl
from hashlib import sha256
import re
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

POOL = recipe.SOURCE / "engine/src/kernels/cpu/pool.cpp"
POOL_API = recipe.SOURCE / "engine/include/strata/kernels/cpu/pool.hpp"
GEN = wide_render.GEN
HEADER = TG / "tg_gap.hpp"
REST = TG / "tg_rest.inc"
STRESS = TG / "tg_gap_stress.cpp"
SOURCES = {
    POOL: "97ebded693486005fc0e0471b9e554189efbfde0c4c286f001f4512b9c4c4a05",
    POOL_API: "89173784025aba73b238b7df1a92613bcb5f2a6eae7cf50e2c4300ef376dae36",
    GEN: "644ad30db2c66ad681b401289ecdb9bf8a1bb88296083c73946cff2c8115aa83",
}
RULES = {
    POOL: "cc4d67671b232a0fc30f3d086b33c9b608dfda7c9a49d1ec400337908df6dddf",
    GEN: "f3c5bee7c56b24d5891ff6f66e2de40fc4e0276b8be6b3158ada81aee113a128",
}
FILES = tuple(dict.fromkeys(control.build.FILES + control.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, control.__file__, HEADER, REST, STRESS, recipe.__file__,
        *(TG / n for n in recipe.FILES), TG / "draft_projection.py",
        TG / "draft_projection.cpp", TG / "draft_split.hpp",
    )
)))


def entry():
    src = control.build.mix.late_entry()
    check(src == (control.work() / GEN.name).read_text(), "fitted entry source")
    src = edit(src, "(row_logit_count+=T)>48", "(row_logit_count+=T)>256")
    dpct = "#include <dpct/dpct.hpp>"
    src = edit(src, dpct, dpct + f'\n#include "{HEADER}"')
    owner = "            int64_t dec_windows = 0, dec_T = 0;"
    src = edit(src, owner, owner + """
            static const int gap_opt=[] {
                const char* v=std::getenv("STRATA_ROW_TG_GAP");
                if(!v) return -1;
                if((*v!='0' && *v!='1') || v[1] || std::getenv("STRATA_POOL_SPIN_US") ||
                   std::getenv("STRATA_DIAG_POOL"))
                    throw std::invalid_argument("TG gap settings");
                return int(*v-'0');
            }();
            const int gap_mode=use_lease ? gap_opt : -1;
            if(gap_mode>=0 && (!use_df2 || !draft_on || o.no_host_worker || n_stages!=1 ||
                !row_engine::active() || o.suffix_draft || o.lookup_chain || drive.d.pool!=&pool ||
                pool.workers()!=5 || !pool.host_works()))
                throw std::logic_error("unsupported TG gap");
            strata::kernels::cpu::tg_gap::Record gap_record;""")
    hook = "                const Clock::time_point tw1 = Clock::now();"
    src = edit(src, hook, hook + """
                strata::kernels::cpu::tg_gap::Interval rest(gap_record,pool,gap_mode);""")
    end = "                draft_trace.finish();"
    src = edit(src, end, end + "\n                rest.wake();")
    report = "            cpu_usage.mark(); cpu_usage.report();"
    return edit(src, report, report + """
            if(!gap_record.report(gap_mode,dec_windows))
                throw std::logic_error("TG gap covered a publication");""")


def pause():
    src = POOL.read_text()
    top = "namespace strata::kernels::cpu {"
    src = edit(src, top, f'#include "{HEADER}"\n#include "{REST}"\n\n' + top)
    # A late worker can observe an old epoch before decrementing parked.
    # In drain it reads this flag before claiming a job. Rewriting false
    # non-atomically in the next range call would race with that read.
    # Change every access in this unit, preserving the class and the
    # acquire/release protocol for the rest of the batch description.
    check(src.count("per_worker_") == 4, "CPU ownership flag")
    flag = "std::atomic_ref<bool>(per_worker_)"
    src = edit(src, "if (per_worker_)", f"if ({flag}.load(std::memory_order_relaxed))")
    for value in ("per_worker", "false", "true"):
        src = edit(src, f"per_worker_ = {value};", f"{flag}.store({value}, std::memory_order_relaxed);")
    pub = "void ExpertPool::publish() {"
    src = edit(src, pub, pub + "\n    tg_gap::release_for_work(*this);")
    clock = "const auto parked_at = std::chrono::steady_clock::now();"
    src = edit(src, clock, clock.removeprefix("const "))
    poll = "            if (std::chrono::steady_clock::now() - parked_at < spin_before_sleep_) continue;"
    return edit(src, poll, """            if (tg_gap::rest(this,id)) {
                parked_at = std::chrono::steady_clock::now();
                continue;
            }
""" + poll)


def units():
    return ((GEN, entry), (POOL, pause))


def commands():
    lines = subprocess.check_output(
        ["/usr/bin/ninja","-t","commands","strata"], cwd=BUILD, timeout=30
    ).splitlines(keepends=True)
    rules = {}
    for source, h in RULES.items():
        line, = [s for s in lines if s.endswith((" -c " + str(source) + "\n").encode())]
        check(sha256(line).hexdigest() == h, source.name)
        compile_args = shlex.split(line.decode())
        rules[source] = compile_args[:compile_args.index("-MD")]
    return rules


def validate():
    check(recipe.BUILD == BUILD and recipe.LOCK == LOCK, "one frozen build")
    unit.validate(FILES)
    pp_link.inputs()
    control.build.bases()
    for path, expected in SOURCES.items():
        check(digest(path) == expected, str(path))
    _, link = recipe.inputs()
    return commands(), link


def identity(work, revision, products, *, render_all):
    check(work != pp_link.CAPACITY and len(products) == 5 and set(products) ==
          {"strata"} | {p.name for p, _ in units()} | {p.with_suffix(".o").name for p, _ in units()},
          "TG wait products")
    for name in FILES:
        check((ROOT / name).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + name), name)
    unit.identity(work, revision, products, FILES)
    if render_all:
        validate()
        for p, emit in units():
            check((work / p.name).read_text() == emit(), p.name)


def link_args(link, target, objects):
    args = link.copy()
    args.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    check(args[args.index("-o") + 1] == "strata" and args.count("libstrata_engine.a") == 2,
          "G25 link")
    args[args.index("-o") + 1] = target
    where = args.index("libstrata_engine.a")
    return args[:where] + objects + args[where:]


def exercise(work, flags, link, environment, verify):
    verify()
    with tempfile.TemporaryDirectory(prefix="strata-gap-test-") as out:
        tmp = Path(out)
        obj = tmp / "test.o"
        binary = tmp / "test"
        pool = work / "pool.o"
        print(command(flags[POOL]+["-iquote",POOL.parent,"-c",STRESS,"-o",obj],
                      BUILD,environment,900), flush=True)
        signed = digest(obj)
        print(command(link_args(link,binary,[obj,pool]),BUILD,environment,900), flush=True)
        def check_test():
            verify()
            check(digest(obj) == signed and set(tmp.iterdir()) == {obj,binary}, "stress inputs")
            return signed, binary.stat().st_size, digest(binary)

        before = check_test()
        print("stress identity", *before, flush=True)
        try:
            raw = command([binary],tmp,environment,180)
            print(raw, flush=True)
            rows = re.findall(r"^stress (.+)$",raw,re.M)
            check(len(rows)==2 and raw.count("TG gap stress PASS")==1, "stress result")
            original, narrowed, automatic = map(int, re.findall(
                r"^restricted (\d+) (\d+) (\d+)$", raw, re.M).pop())
            check(raw.count("restricted ") == 1 and original>=6 and narrowed==1 and automatic!=5,
                  "restricted affinity contrast")
            for i,line in enumerate(rows):
                n, gaps, entered, *counts, unexpected = map(int,line.split())
                check((n,gaps,unexpected)==(i,2049,1) and len(counts)==5 and
                      entered==sum(counts) and min(counts)>0 and max(counts)<=gaps, "stress cases")
        finally:
            check(check_test() == before, "stress image")


def build():
    flags, link = validate()
    control.guard(full=True)
    old = control.work()
    environment = env()
    check("STRATA_NUMA_SPLIT" not in environment and "STRATA_POOL_SPIN_US" not in environment and
          "STRATA_DIAG_POOL" not in environment,
          "G25 defaults")
    work = Path(tempfile.mkdtemp(prefix="strata-row-gap-"))
    print(sys.argv[1], work, flush=True)
    images = {}
    rendered = {}
    for source, emit in units():
        args = flags[source]
        src = work / source.name
        obj = src.with_suffix(".o")
        rendered[source] = emit()
        src.write_text(rendered[source])
        check(src.read_text() == rendered[source], source.name)
        print(command(args + ["-iquote", source.parent, "-c", src, "-o", obj],
                      BUILD, environment, 900), flush=True)
        images[source] = (obj, digest(obj))

    def recheck():
        check(validate() == (flags, link), "TG settings")
        control.guard()
        for source, _ in units():
            obj, sha = images[source]
            check((work / source.name).read_text() == rendered[source] and digest(obj) == sha, source.name)

    exercise(work,flags,link,environment,recheck)
    # Keep every accelerator path and host interface of rebuild_build.
    # Supply the pool object before the G25 archives. There is no change
    # to the original header or the layout of the class.
    replay = {p: old / p.with_suffix(".o").name for p, _ in control.build.units() if p != GEN}
    active = dict(replay)
    active.update({p: v[0] for p, v in images.items()})
    original = sources()
    objects = [BASE / name for name in ("engine_host.o","engine_device.o","sweep.o")]
    objects.extend(active.get(p, BASE / (p.stem + ".o")) for p in original)
    objects.extend(p for src, p in active.items() if src not in original)
    check(GEN in original and POOL not in original and set(active.values()) <= set(objects)
          and len(set(objects))==len(objects) and len(replay)==5 and len(images)==2,
          "TG substitutions")
    recheck()
    print(command(link_args(link,work/"strata",objects),BUILD,environment,900), flush=True)
    recheck()
    control.guard(full=True)
    verified = manifest(work)
    identity(work, sys.argv[1], verified, render_all=True)
    print(json.dumps(verified), flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
