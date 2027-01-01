"""Build the isolated serial TG Q8_1 producer against the exact replay worker."""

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
import draft_projection as recipe

VERIFY = CORE / "verify.cpp"
GEN = wide_render.GEN
HEADER = TG / "verify_gr.hpp"
GR = recipe.SOURCE / "engine/sycl/src/kernels/cuda/fused_gr.dp.cpp"
SOURCES = {
    GR: "b0a5e57477b1e488e130bb77bd5e240c5d1ea847d00223385d61c49ecded81cc",
    GR.with_name("native_mmvq.dp.cpp"): "7acc1c7ff9e648d5c0cb312a62941f9f952afc3b3951cae72ae18b182275cf28",
    GR.with_name("shared_expert.dp.cpp"): "7edf74a0eecc57662bb69972c0046ebc9e0c379a260233d1c63d2f09bc7c5f6c",
    recipe.SOURCE / "engine/sycl/include/strata/kernels/q8_1_finite.hpp":
        "6a3c49cabd87bf2b0b2f163c03986066f13c708c96adc34a83ad0234918e115b",
    recipe.SOURCE / "engine/include/strata/kernels/fused_gr.hpp":
        "c0c18eb004dca942b1db0a9c216235c0c5dd59356012efb8484c0af1e40e604b",
}
COMPILE = "fe017ab2700a6974fd716725259e4a74ded9d13c01df24e480070c4dc3b12fc2"
FILES = tuple(dict.fromkeys(control.build.FILES + control.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, control.__file__, HEADER, recipe.__file__, TG / "draft_projection.cpp", TG / "draft_split.hpp",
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
    src = edit(src, owner, "        row_tg::gr::Audit producer_audit(*main_stream);\n" + owner)
    hook = "                    row_tg::MirrorWindow tg_scope(tg_victims.window(host_res.data()), T);"
    src = edit(src, hook, hook + """
                    row_tg::gr::Window producer(T, use_lease, producer_audit);""")
    finish = "                    tg_scope.complete();"
    return include(edit(src, finish, finish + "\n                    producer.complete();"))


def bind(src):
    group = "        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {"
    src = edit(src, group, "        auto *tg_gr = row_tg::gr::current;\n" + group + r"""
            const bool emit = tg_gr && tg_gr->wants(half);
            if (tg_gr) {
                tg_gr->valid &= tb == 0 && n == T && N == 2048 && grp == 0;
                tg_gr->armed = emit;
                tg_gr->submitted = false;
                if (emit && tg_gr->audit.device) {
                    cs->memset(xq_, 0xa5, n * row_tg::gr::row_bytes);
                    cs->memset(sh_xq_, 0x5a, n * row_tg::gr::row_bytes);
                }
            }""")
    assign = "                if (qcnt_ != nullptr || (b60_gr_q8_requested() && n==1)) {"
    src = edit(src, assign, """                if (emit) {
                    a.q8_mixed = xq_ + size_t(t - tb) * row_tg::gr::row_bytes;
                } else """ + assign.strip())
    src = edit(src, "return fused_gr_read_multi(fa, n,", "const bool ready = fused_gr_read_multi(fa, n,")
    stamp = "                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));"
    src = edit(src, stamp, stamp + """
            if (tg_gr) {
                tg_gr->valid &= ready == emit && tg_gr->submitted == emit;
                tg_gr->armed = false;
                tg_gr->made[half] += ready;
            }
            return ready;""")
    mixed = "        float* xm = mixed_ + tb * N;"
    src = edit(src, mixed, mixed + r"""
        auto tg_consume = [&](int half) {
            ++tg_gr->used[half];
            if (!tg_gr->audit.device) return;
            // This stream owns both buffers. The fork is excluded before capture.
            native_quantize_q8_1(xm, sh_xq_, (int) N, n, cs);
            const uint8_t *actual = xq_, *reference = sh_xq_;
            constexpr int lanes = row_tg::gr::lanes;
            auto *counts = tg_gr->audit.device + (2 * l + half) * lanes;
            const int bytes = n * row_tg::gr::row_bytes;
            cs->parallel_for<row_tg::gr::Compare>(sycl::range<1>(lanes), [=](sycl::id<1> id) {
                const int lane = (int)id[0];
                for (int j = lane; j < bytes; j += lanes) {
                    if (actual[j] != reference[j]) {
                        counts[lane] = 0x80000000u | uint32_t(j);
                        return;
                    }
                }
                ++counts[lane];
            });
        };""")
    attn = "                if (!q8_attn) native_quantize_q8_1(xm, xq_, (int) N, n, cs);"
    check(src.count(attn) == 2, "GDN and QSA")
    src = src.replace(attn, attn + "\n                else if (tg_gr) tg_consume(0);")
    # The shared expert consumes xq_. The routed experts use their original
    # row input and preserve their own independent nat_xq_ flag and buffers.
    ffn = "        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);"
    src = edit(src, ffn, """        const bool has_image = gr_read_group(1, true, inj_, inj2_);
        const bool tg_shared = tg_gr && tg_gr->wants(1) && has_image;
        const bool q8_ffn = has_image && !tg_shared;""")
    use = "                shared_expert_multi(n, xm, sh_bf16_"
    src = edit(src, use, "                if (tg_shared) tg_consume(1);\n" + use)
    ready = "                                    qdedup ? (const void*) (nat_xq_"
    return edit(src, ready, "                                    tg_shared ? (const void*) xq_ :\n" + ready)


def verifier():
    path = BASE / VERIFY.name
    check(digest(path) == "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a",
          "serial verifier")
    src = path.read_text()
    key = "ar_off_ ? exec_nr_[T] : exec_[T]"
    check(src.count(key) == 2, "TG graph cache and launch")
    src = src.replace(key, "(ar_off_ || row_tg::gr::current) ? exec_nr_[T] : exec_[T]")
    # exec_nr_ is otherwise only reachable on an all-resident worker.
    # Reject that worker before selecting either slot, including PP.
    old = "    if (!capture(T, err) || !capture_commit(err)) return false;"
    src = edit(src, old, r"""    if (row_tg::gr::setting() >= 0 &&
        (all_resident_ || ar_off_ || ep_on() || batch_rec_ || device_plan_ ||
         g_stepped || verify_eager_on() || split_ || lb_ != 0 || le_ != 40 ||
         max_blocks_ != 262146 || !row_engine::active() || g.n_embd != 2048 ||
         sh_stream_on() || g_qfuse() || g_qdedup() || b60_gr_q8_requested() ||
         !std::getenv("STRATA_ROW_SKIP_Q8") || !xq_ || !sh_xq_ || xq_ == sh_xq_)) {
        err = "unsupported serial verifier for TG GR";
        return false;
    }
""" + old)
    src = bind(src)
    prefix, tail = src.split("bool Verifier::capture(int T,", 1)
    end = "    if (!ok || ce1 != 0) {"
    tail = edit(tail, end, r"""    if (ok && ce == 0 && ce1 == 0) {
        if (auto *tg = row_tg::gr::current) {
            if (!tg->covered(T)) {
                delete graph;
                err = "TG GR capture coverage";
                return false;
            }
            std::fprintf(stderr, "ROWTGGR %d %d %d %d %d %d\n", T, tg->mode,
                         tg->made[0], tg->made[1], tg->used[0], tg->used[1]);
        } else if (row_tg::gr::setting() >= 0) {
            std::fprintf(stderr, "ROWBASEGR %d\n", T);
        }
    }
""" + end)
    return include(prefix + "bool Verifier::capture(int T," + tail)


def kernels():
    src = GR.read_text()
    start = "__dpct_inline__ void gf_postop(GrMulti m) {"
    src = edit(src, start, "template<bool Produce=false>\n" + start)
    pos = src.index(start)
    end = src.index("bool gf_enabled(", pos)
    src = src[:pos] + edit(src[pos:end], "    GR_PICK(m,k,mixed)[d]=sum/(float)HC;", r"""    const float xi=sum/(float)HC;
    GR_PICK(m,k,mixed)[d]=xi;
    if constexpr(Produce) {
        // Exactly one 32-element block per subgroup. Preserve the independent
        // XOR reductions and the same finite conversion as native_quantize_q8_1.
        const float amax=b60_gr_q8_warp_max(sycl::fabs(xi));
        const float total=warp_sum(xi);
        const float scale=q8_1_finite(amax/127.0f);
        auto* image=reinterpret_cast<Q81Block*>(GR_PICK(m,k,q8_mixed));
        image[d/32].qs[d&31]=q8_1_quant(xi,scale,amax);
        if((d&31)==0)image[d/32].ds=q8_1_ds(scale,total);
    }""") + src[end:]
    decl = "template<int E> class GfPostop;"
    src = edit(src, decl, decl + "\ntemplate<int E> class TgGrPostop;")
    launch = """    st->parallel_for<GfPostop<E>>(sycl::nd_range<3>(sycl::range<3>(1,1,((m.T*N+127)/128)*128),sycl::range<3>(1,1,128)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {gf_postop(m);});"""
    src = edit(src, launch, """    if (auto* tg=row_tg::gr::current; tg && tg->armed) {
        bool ready=!tg->submitted && m.T==tg->width && N==2048 && m.a[0].q8_mixed;
        for (int t=0; ready && t<m.T; ++t) {
            ready=m.a[t].q8_mixed==m.a[0].q8_mixed+size_t(t)*row_tg::gr::row_bytes &&
                  uintptr_t(m.a[t].q8_mixed)%alignof(Q81Block)==0;
        }
        if (ready) {
            st->parallel_for<TgGrPostop<E>>(sycl::nd_range<3>(sycl::range<3>(1,1,m.T*N),sycl::range<3>(1,1,128)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {gf_postop<true>(m);});
            tg->submitted=true;
            return;
        }
        tg->valid=false;
    }
""" + launch)
    return include(edit(src, "    return private_q8; // only the private T1 branch writes the image; all other paths retain fallback",
                        """    auto *tg=row_tg::gr::current;
    return private_q8 || (tg && tg->armed && tg->submitted);"""))


def units():
    return ((GEN, entry), (VERIFY, verifier), (GR, kernels))


def validate():
    check(recipe.BUILD == BUILD and recipe.LOCK == LOCK, "one frozen build")
    unit.validate(FILES)
    pp_link.inputs()
    control.build.bases()
    for path, expected in SOURCES.items():
        check(digest(path) == expected, str(path))
    return recipe.inputs()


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
    work = Path(tempfile.mkdtemp(prefix="strata-row-producer-"))
    print(sys.argv[1], work, flush=True)
    images = {}
    for source, emit in units():
        (line,) = [s for s in lines if s.endswith(" -c " + str(source))]
        compile_args = shlex.split(line)
        args = compile_args[:compile_args.index("-MD")]
        if source == GR:
            check(args == flags and sha256((line + "\n").encode()).hexdigest() == COMPILE,
                  "device options")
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
    # recompiled GR TU preserves the PP entry and adds a TG-only producer.
    replay = {p: old / p.with_suffix(".o").name for p, _ in control.build.units() if p != GEN}
    active = dict(replay)
    active.update({p: v[0] for p, v in images.items()})
    original = sources()
    objects = [BASE / name for name in ("engine_host.o", "engine_device.o", "sweep.o")]
    objects.extend(active.get(p, BASE / (p.stem + ".o")) for p in original)
    objects.extend(p for src, p in active.items() if src not in original)
    check(GEN in original and VERIFY in original and GR not in original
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
