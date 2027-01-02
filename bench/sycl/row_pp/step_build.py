"""Test TG-only GDN graphs alongside the unmodified PP and commit graphs."""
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
import tg_step as recipe

VERIFY = CORE / "verify.cpp"
GEN = wide_render.GEN
HEADER = TG / "tg_step_window.hpp"
SOURCES = {
    VERIFY: "8ea9e483c8ba7c9346c716037d48c3356efb748c6cd2164369e0603beff0e21b",
    GEN: "644ad30db2c66ad681b401289ecdb9bf8a1bb88296083c73946cff2c8115aa83",
}
RULES = {
    VERIFY: "a8f09b8a121d02c20ea5d87ba5413f726e13ea50dc8332fa048ec7aae40799f5",
    GEN: "f3c5bee7c56b24d5891ff6f66e2de40fc4e0276b8be6b3158ada81aee113a128",
}
FILES = tuple(dict.fromkeys(control.build.FILES + control.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, control.__file__, HEADER, TG / "tg_step_meter.hpp",
        *(TG / n for n in recipe.FILES), TG / "draft_projection.py",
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
    src = edit(src, owner, "        row_tg::step_trial::Audit step_audit(*main_stream);\n" + owner)
    marker = "            tg_victims.begin(ss, use_lease);"
    src = edit(src, marker, marker+"\n            auto tg_meter = row_tg::step_meter::Meter::create(use_lease);")
    marker = "            cpu_usage.mark(); cpu_usage.report();"
    src = edit(src, marker, marker+"\n            if (tg_meter) tg_meter->print();")
    hook = "                    row_tg::MirrorWindow tg_scope(tg_victims.window(host_res.data()), T);"
    src = edit(src, hook, hook + """
                    row_tg::step_trial::Window tg_step(T, use_lease, step_audit);
                    row_tg::step_meter::Observe tg_marks(tg_meter.get(),T);""")
    finish = "                    tg_scope.complete();"
    src = edit(src, finish, "                    tg_marks.end();\n                    tg_step.complete(*ver.stream());\n" + finish)
    # Diagnostic-only full vocabulary capture for a 50-window request.
    # The production path never supplies this descriptor.
    src = edit(src, "(row_logit_count+=T)>48", "(row_logit_count+=T)>256")
    return include(src)


def markers(src):
    # Instrument only the ordinary, serial ver.run call. The batch and
    # stepped loops have their own timing and are not admitted here.
    first = src.index("bool Verifier::run(int T,")
    end = src.index("    t_prev_end = t_done;", first)
    seq = src[first:end]
    start = "    if (!capture(T, err) || !capture_commit(err)) return false;"
    seq = edit(seq, start, start + """
    auto* tg_meter = row_tg::step_meter::active;
    if (tg_meter) tg_meter->at(0);""")
    for i, key in enumerate(("    const Clock::time_point t_launch = Clock::now();",
                             "    volatile uint32_t* const seq = h_seq_;"),1):
        seq = edit(seq, key, key + f"\n    if (tg_meter) tg_meter->at({i});")
    point = seq.index("    for (int64_t k = 0; !no_host && k < steps; ++k) {")
    body = seq[point:]
    for i,key in enumerate(("        const Clock::time_point a = Clock::now();",
                            "        const Clock::time_point b = Clock::now();",
                            "        if (pool != nullptr)\n            pool(user, h_x_",
                            "        if (remote_opt_) remote_opt_->end();",
                            "        ms_pool += ms_since(b);")):
        mark = f"        if (tg_meter) tg_meter->at({3+i}+int(l)*5);"
        body = edit(body,key, key+"\n"+mark if i in (1,4) else mark+"\n"+key)
    last = "    const Clock::time_point t_done = Clock::now();"
    body = edit(body, last, last + "\n    if (tg_meter) tg_meter->at(203);")
    return src[:first] + seq[:point] + body + src[end:]


def verifier():
    path = BASE / VERIFY.name
    check(digest(path) == "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a",
          "serial verifier")
    src = markers(path.read_text())
    key = "ar_off_ ? exec_nr_[T] : exec_[T]"
    check(src.count(key) == 2, "TG graph cache and launch")
    src = src.replace(key, "(ar_off_ || row_tg::step_trial::current) ? exec_nr_[T] : exec_[T]")
    # exec_nr_ is otherwise only reachable on an all-resident worker.
    # Reject that worker before selecting either slot, including PP.
    old = "    if (!capture(T, err) || !capture_commit(err)) return false;"
    src = edit(src, old, r"""    if (row_tg::step_trial::setting() >= 0 &&
        (all_resident_ || ar_off_ || ep_on() || batch_rec_ || device_plan_ ||
         g_stepped || verify_eager_on() || split_ || lb_ != 0 || le_ != 40 ||
         max_blocks_ != 262146 || !row_engine::active() || g.n_embd != 2048 ||
         sh_stream_on() || g_qfuse() || g_qdedup() || b60_gr_q8_requested() ||
         !std::getenv("STRATA_ROW_SKIP_Q8") || !xq_ || !sh_xq_ || xq_ == sh_xq_)) {
        err = "unsupported serial verifier for TG step";
        return false;
    }
""" + old)
    prefix, tail = src.split("bool Verifier::capture(int T,", 1)
    end = "    if (!ok || ce1 != 0) {"
    tail = edit(tail, end, r"""    if (ok && ce == 0 && ce1 == 0) {
        if (auto *tg = row_tg::step_trial::current) {
            if (tg->calls != 30 || tg->width != T) {
                delete graph;
                err = "TG step capture coverage";
                return false;
            }
            std::fprintf(stderr, "ROWTGSTEP %d %d %d %d\n", T, tg->mode, tg->mask, tg->calls);
        } else if (row_tg::step_trial::setting() >= 0) {
            std::fprintf(stderr, "ROWBASESTEP %d\n", T);
        }
    }
""" + end)
    src = include(prefix + "bool Verifier::capture(int T," + tail)
    body = (TG / "tg_step.hpp").read_text().removeprefix("#pragma once\n")
    body = edit(body, '#include "tg_step.inc"', recipe.render())
    src = edit(src, f'#include "{HEADER}"', f'#include "{HEADER}"\n' + body)
    # Neither PP nor accepted-prefix commit goes through this branch.
    src = edit(src, "                if (batch_rec_ && gdn_groups_on && te - tb <= 8) {", """
                auto* step_tg = row_tg::step_trial::current;
                bool step_packed = false;
                if (step_tg) {
                    step_tg->issue(int(l),n,tb,te,int(C),int(HK),int(HV),self_commit,g_qfuse(),cs,xq_);
                    step_packed = step_tg->mask > 0 && (step_tg->mask & 4);
                }
                if (batch_rec_ && gdn_groups_on && te - tb <= 8) {""")
    call = "                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,"
    src = edit(src, call, r"""                if (step_tg && step_tg->mask > 0) {
                    auto issue_step = [&]<int Mask>() {
                        strata::kernels::tg_step::issue<Mask>(*cs,state,hb,int(C),gate,beta,z_,
                                (const float*) wnm->data,EPS,y_,int(HK),int(HV),te,xq_);
                    };
                    switch (step_tg->mask) {
                    case 2: issue_step.template operator()<2>(); break;
                    case 6: issue_step.template operator()<6>(); break;
                    default: throw std::logic_error("unbuilt TG step");
                    }
                } else
""" + call)
    quant = "if (!g_qfuse()) native_quantize_q8_1(y_ + (size_t) tb * ZV, xq_, (int) ZV, n, cs);"
    return edit(src, quant, quant.replace("!g_qfuse()", "!g_qfuse() && !step_packed") + r"""
                if (step_tg && step_tg->mask>0 && step_tg->audit.state) {
                    using Trial = row_tg::step_trial::Audit;
                    auto* scratch = step_tg->audit.state;
                    auto* counter = scratch + (step_tg->calls-1);
                    auto* aux = reinterpret_cast<float*>(scratch+Trial::base);
                    auto* aq = scratch+Trial::base+8*Trial::row;
                    gdn_step_norm_multi(state,hb,int(C),gate,beta,z_,(const float*)wnm->data,
                                        EPS,aux,int(HK),int(HV),te,nullptr,cs,0,nullptr);
                    native_quantize_q8_1(aux,aq,int(ZV),n,cs);
                    const float* fp = y_;
                    const auto* bytes = reinterpret_cast<const unsigned char*>(xq_);
                    const auto* expected = reinterpret_cast<const unsigned char*>(aq);
                    cs->parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it){
                        const int lane = int(it.get_local_linear_id());
                        unsigned bad = 0;
                        for(int i=lane;i<n*Trial::row;i+=256) {
                            unsigned a=sycl::bit_cast<unsigned>(fp[i]), b=sycl::bit_cast<unsigned>(aux[i]);
                            bad |= unsigned(a!=b || (a&0x7f800000u)==0x7f800000u);
                        }
                        for(int i=lane;i<n*Trial::words*4;i+=256)
                            bad |= unsigned(bytes[i]!=expected[i]);
                        bad = sycl::reduce_over_group(it.get_group(),bad,sycl::bit_or<unsigned>());
                        if(!lane) *counter = bad ? UINT32_MAX : (*counter+1u);
                    });
                }
""")


def units():
    return ((GEN,entry),(VERIFY,verifier))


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
          "TG step products")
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


def build():
    flags, link = validate()
    control.guard(full=True)
    old = control.work()
    environment = env()
    check("STRATA_NUMA_SPLIT" not in environment and "STRATA_POOL_SPIN_US" not in environment and
          "STRATA_DIAG_POOL" not in environment,
          "G25 defaults")
    work = Path(tempfile.mkdtemp(prefix="strata-row-stepcheck-"))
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

    # Only the serial verifier and its TG entry differ. Both replay
    # the full PP route and host path of the retained worker.
    replay = {p: old / p.with_suffix(".o").name for p, _ in control.build.units() if p != GEN}
    active = dict(replay)
    active.update({p: v[0] for p, v in images.items()})
    original = sources()
    objects = [BASE / name for name in ("engine_host.o","engine_device.o","sweep.o")]
    objects.extend(active.get(p, BASE / (p.stem + ".o")) for p in original)
    objects.extend(p for src, p in active.items() if src not in original)
    check(GEN in original and VERIFY in original and set(active.values()) <= set(objects)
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
