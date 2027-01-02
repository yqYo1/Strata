"""Link paired dense TG verification with the fitted PP and victim paths."""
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
HEADER = TG / "grid_window.hpp"
DOT = TG / "dense_tg.hpp"
TARGET = recipe.SOURCE / "engine/sycl/src/kernels/cuda/native_mmvq.dp.cpp"
SOURCES = {
    TARGET: "7acc1c7ff9e648d5c0cb312a62941f9f952afc3b3951cae72ae18b182275cf28",
    TARGET.with_name("shared_expert.dp.cpp"): "7edf74a0eecc57662bb69972c0046ebc9e0c379a260233d1c63d2f09bc7c5f6c",
    recipe.SOURCE / "engine/sycl/include/b60_mtp_q8_cache.hpp":
        "8f7acff5465a0bb02a529a2974ea1bc00c060bcaa3d20a0c11f5d2fd2c440e46",
}
COMPILE = "a0ef212edf174eb45cd625087c902dffe794d3821aad3da51db1c52720d3e69f"
FILES = tuple(dict.fromkeys(control.build.FILES + control.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT)) for p in (
        __file__, control.__file__, HEADER, DOT, recipe.__file__, TG / "draft_projection.cpp", TG / "draft_split.hpp",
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
    src = edit(src, owner, "        row_tg::grid::Audit dense_audit(*main_stream);\n" + owner)
    hook = "                    row_tg::MirrorWindow tg_scope(tg_victims.window(host_res.data()), T);"
    src = edit(src, hook, hook + """
                    row_tg::grid::Window projection(T, use_lease, dense_audit);""")
    finish = "                    tg_scope.complete();"
    # Diagnostic-only full vocabulary capture for a 50-window request.
    # The production path never supplies this descriptor.
    src = edit(src, "(row_logit_count+=T)>48", "(row_logit_count+=T)>256")
    return include(edit(src, finish, finish + "\n                    projection.complete(*ver.stream());"))


def layers(src):
    # PLE precedes the layer's first GR. Include only the native dense
    # projections through the shared expert, never PLE or the language head.
    group = "        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {"
    src = edit(src, group, """        if (auto *d = row_tg::grid::current) d->begin(l, n, tb, grp, cs);
""" + group)
    mark = "                sg_gated_[grp] = sg_ready;"
    return edit(src, mark, mark + """
                if (auto *d = row_tg::grid::current) d->finish();""")


def verifier():
    path = BASE / VERIFY.name
    check(digest(path) == "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a",
          "serial verifier")
    src = path.read_text()
    key = "ar_off_ ? exec_nr_[T] : exec_[T]"
    check(src.count(key) == 2, "TG graph cache and launch")
    src = src.replace(key, "(ar_off_ || row_tg::grid::current) ? exec_nr_[T] : exec_[T]")
    # exec_nr_ is otherwise only reachable on an all-resident worker.
    # Reject that worker before selecting either slot, including PP.
    old = "    if (!capture(T, err) || !capture_commit(err)) return false;"
    src = edit(src, old, r"""    if (row_tg::grid::setting() >= 0 &&
        (all_resident_ || ar_off_ || ep_on() || batch_rec_ || device_plan_ ||
         g_stepped || verify_eager_on() || split_ || lb_ != 0 || le_ != 40 ||
         max_blocks_ != 262146 || !row_engine::active() || g.n_embd != 2048 ||
         sh_stream_on() || g_qfuse() || g_qdedup() || b60_gr_q8_requested() ||
         !std::getenv("STRATA_ROW_SKIP_Q8") || !xq_ || !sh_xq_ || xq_ == sh_xq_)) {
        err = "unsupported serial verifier for TG dense";
        return false;
    }
""" + old)
    src = layers(src)
    prefix, tail = src.split("bool Verifier::capture(int T,", 1)
    end = "    if (!ok || ce1 != 0) {"
    tail = edit(tail, end, r"""    if (ok && ce == 0 && ce1 == 0) {
        if (auto *tg = row_tg::grid::current) {
            if (!tg->covered(T)) {
                delete graph;
                err = "TG dense capture coverage";
                return false;
            }
            std::fprintf(stderr, "ROWTGPAIR %d %d %d %d %d %d %d\n", T, tg->mode, tg->mask + 1,
                         tg->issued, tg->made, tg->total, tg->pairs);
        } else if (row_tg::grid::setting() >= 0) {
            std::fprintf(stderr, "ROWBASEPAIR %d\n", T);
        }
    }
""" + end)
    return include(prefix + "bool Verifier::capture(int T," + tail)


def kernels():
    src = include(TARGET.read_text())
    src = edit(src, f'#include "{HEADER}"', f'#include "{HEADER}"\n#include "{DOT}"')
    step = "                b60_mtp_q8_multi_soa_probe(cached,x_q8_1,y,n_in,n_out,ncols,stream);return;"
    return edit(src, step, r"""                if (auto *d = row_tg::grid::current; d && d->armed) {
                    const int serial = d->admit(ncols,n_in,n_out,x_q8_1,stream);
                    if (serial >= 0) {
                        // Both selected pairs are consecutive calls on one queue.
                        // Do not delay the producer of any intervening operation.
                        if (d->kind == 1) {
                            d->pending = cached;
                            d->first_y = y;
                            return;
                        }
                        const bool joined = d->kind == 2;
                        using Audit = row_tg::grid::Audit;
                        auto *counts = d->audit.device;
                        const int size = ncols * n_out;
                        const void *w0 = joined ? d->pending : cached;
                        float *y0 = joined ? d->first_y : y;
                        if (counts) {
                            q->memset(d->audit.image(0) - Audit::edge, 0xfe, 2 * Audit::stride * 4);
                            q->memset(d->audit.image(2) - Audit::edge, 0xfd, 2 * Audit::stride * 4);
                            for (int i = 0; i <= int(joined); ++i) {
                                q->memset(i ? y : y0, 0xff, size * 4);
                                b60_mtp_q8_multi_soa_probe(i ? cached : w0, x_q8_1,
                                    d->audit.image(i), n_in, n_out, ncols, stream);
                            }
                        }
                        auto submit = [&](float *p0, float *p1) {
                            auto fixed = [&]<int W>() {
                                if (joined)
                                    row_tg::dense::pair<W>(*q,w0,cached,x_q8_1,p0,p1,n_in,n_out,ncols);
                                else
                                    row_tg::dense::project<W ? 4 : 0,W>(*q,w0,x_q8_1,p0,n_in,n_out,ncols);
                            };
                            if (!(d->mask & 4)) fixed.template operator()<0>();
                            else if (ncols == 2) fixed.template operator()<2>();
                            else if (ncols == 3) fixed.template operator()<3>();
                            else if (ncols == 4) fixed.template operator()<4>();
                            else throw std::logic_error("TG paired width");
                        };
                        submit(y0, y);
                        if (counts) {
                            submit(d->audit.image(2), d->audit.image(3));
                            const float *ref = d->audit.image(0);
                            const float *copy = d->audit.image(2);
                            q->parallel_for<row_tg::grid::PairCompare>(
                                sycl::range<1>(Audit::lanes), [=](sycl::id<1> pos) {
                                const int lane = pos[0];
                                for (int i = 0; i < 2; ++i) {
                                    bool same = true;
                                    const int index = serial - int(joined) + i;
                                    for (int j = lane - Audit::edge; j < Audit::length + Audit::edge; j += Audit::lanes) {
                                        const int at = i * Audit::stride + j;
                                        const auto a = sycl::bit_cast<uint32_t>(ref[at]);
                                        const auto b = sycl::bit_cast<uint32_t>(copy[at]);
                                        if (i <= int(joined) && j >= 0 && j < size) {
                                            const float value = (i ? y : y0)[j];
                                            same &= sycl::isfinite(value) && a == b &&
                                                    b == sycl::bit_cast<uint32_t>(value);
                                        } else {
                                            same &= a == 0xfefefefeu && b == 0xfdfdfdfdu;
                                        }
                                    }
                                    if (i > int(joined)) {
                                        if (!same) counts[serial * Audit::lanes + lane] = 0;
                                    } else if (same) {
                                        ++counts[index * Audit::lanes + lane];
                                    }
                                }
                            });
                        }
                        d->pairs += joined;
                        d->pending = nullptr;
                        d->first_y = nullptr;
                        return;
                    }
                }
""" + step)


def units():
    return ((GEN, entry), (VERIFY, verifier), (TARGET, kernels))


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
    work = Path(tempfile.mkdtemp(prefix="strata-row-gridverify-"))
    print(sys.argv[1], work, flush=True)
    images = {}
    for source, emit in units():
        (line,) = [s for s in lines if s.endswith(" -c " + str(source))]
        compile_args = shlex.split(line)
        args = compile_args[:compile_args.index("-MD")]
        if source == TARGET:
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
    # recompiled Q8 TU preserves original operators outside TG capture.
    replay = {p: old / p.with_suffix(".o").name for p, _ in control.build.units() if p != GEN}
    active = dict(replay)
    active.update({p: v[0] for p, v in images.items()})
    original = sources()
    objects = [BASE / name for name in ("engine_host.o", "engine_device.o", "sweep.o")]
    objects.extend(active.get(p, BASE / (p.stem + ".o")) for p in original)
    objects.extend(p for src, p in active.items() if src not in original)
    check(GEN in original and VERIFY in original and TARGET not in original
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
