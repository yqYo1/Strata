"""Assemble a serial Unbound TG mirror using the established 1M host and device images."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reserve_build
from reserve_build import ROOT, LOCK, check, unit, pp_link
from pp_link import BASE, BUILD, CAPACITY, CORE, command, digest, env, manifest, sources

GEN = pp_link.public.build.GEN
ARENA = CORE / "expert_source.cpp"
HEADERS = (HERE / "mirror_view.hpp", HERE / "mirror_owner.hpp")
FILES = tuple(dict.fromkeys(reserve_build.FILES + tuple(
    str(p.relative_to(ROOT)) for p in (Path(__file__).resolve(), *HEADERS)
)))


def edit(src, old, new):
    check(src.count(old) == 1, ("TG mirror anchor", old[:54], src.count(old)))
    return src.replace(old, new)


def dispatch():
    src = (BASE / ARENA.name).read_text()
    check(sha256(src.encode()).hexdigest() ==
          "b793fabbab7e21ed8f82f01678e45e8b3a71d539afd42dc821a186b56c1f2893", "row source")
    src = '#include "mirror_view.hpp"\n' + src
    mark = "        int nd = 0, nmiss = 0;"
    src = edit(src, mark, mark + """
        // The caller installs this view around the TG verifier only.
        auto *tg = row_tg::MirrorView::current;
        if (tg) {
            if (!native || d.layers != static_cast<int64_t>(tg->layers % 40) ||
                d.n_expert != 256 || n_tok != tg->width || k != 8 ||
                d.pcie_num || d.remote_count || d.peer) {
                d.failed = true;
                d.fail = "TG mirror dispatch";
                return;
            }
            ++tg->layers;
        }""")
    src = edit(src, "&& !helper_holds(e)) ++nmiss;", """&& !helper_holds(e) &&
                    !(tg && tg->find(int(d.layers)*256+e))) ++nmiss;""")
    mark = "                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {"
    src = edit(src, mark, """                } else if (tg && tg->find(int(d.layers)*256+e)) {
                    // A concurrent promotion to the main table always wins.
                    kd = 0;
                    ptr = reinterpret_cast<unsigned long long>(tg->find(int(d.layers)*256+e));
""" + mark)
    return edit(src, """            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) kind[i] = kd;""", """            int uses = 0;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    kind[i] = kd;
                    ++uses;
                }
            if (tg && unsigned(e) < 256) {
                const int key = int(d.layers)*256+e;
                if (d.host_res[key] < 0) tg->observe(key, uses, kd == 0);
            }""")


def entry():
    src = (CAPACITY / GEN.name).read_text()
    check(sha256(src.encode()).hexdigest() ==
          "ea6daa83d5ace1a08407fe1158cf777ca94d1aeae24277d951d31303bfddd11e", "1M entry")
    marker = "#include <sycl/sycl.hpp>"
    src = edit(src, marker, marker + '\n#include "mirror_owner.hpp"')
    # Include only the existing contiguous-page hash path of the physical
    # extent probe, without changing any other context or request logic.
    hash_start = "                    // Whole pages cover the same contiguous byte sequence"
    guard = "#if defined(STRATA_Q4_CONTEXT_GATE)\n" + hash_start
    src = edit(src, guard, hash_start)
    hash_end = "#endif\n                    for (int64_t pg = c0 / ps; pg * ps < c1; ++pg)"
    src = edit(src, hash_end, hash_end.split("\n", 1)[1])
    # The verifier owns its own queue. It must drain its outstanding
    # expert reads before the independent bank can be released.
    declaration = "        strata::core::Verifier ver;\n        strata::core::VerifyHits vh;\n        int32_t* usage_dev_srv"
    src = edit(src, declaration, "        row_tg::Mirror tg_mirror(*main_stream);\n" + declaration)
    marker = "        const int64_t input_output_limit = o.max_context - (row_full_context ? 0 : 8);"
    src = edit(src, marker, marker + """
        if (!row_full_context || srcp != &arena_src || o.adapt_async || o.spec_split ||
            !d_res || xcache.slots() != 2018 || host_res.size() != 40*256 ||
            o.max_context != 1048576 || drive.d.pcie_num || sycl_mirror_adapt() ||
            std::getenv("STRATA_VERIFY_STEPPED") || std::getenv("STRATA_VERIFY_EAGER") ||
            std::getenv("STRATA_SYCL_NO_GRAPH") || std::getenv("STRATA_ROW_ROUTE_FILE") ||
            std::getenv("STRATA_ROW_TG_TAIL"))
            throw std::logic_error("unsupported TG mirror worker");
        tg_mirror.open(arena_src, strata::kernels::cpu::expert_layout(), profile);""")
    marker = "            const Clock::time_point d0 = Clock::now();"
    src = edit(src, marker, marker + """
            bool mirror_turn = !cancelled;
#if defined(STRATA_Q4_CONTEXT_GATE)
            mirror_turn = mirror_turn && !fill_context;
#endif
            if (!row_policy.automatic || drive.d.pcie_num || piped)
                throw std::logic_error("unsupported TG mirror request");
            auto *tg_view = mirror_turn ? tg_mirror.begin(arena_src, host_res.data()) : nullptr;""")
    marker = "                if (!ver.run(T, window.data(), p, win_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {"
    limit = "                if (row_logits_fd) {"
    check(src.count(marker) == 1, "serial TG")
    begin = src.index(marker)
    end = src.index(limit, begin)
    body = src[begin:end]
    check(body.count("ver.run(") == 1 and len(body) < 640, "verifier scope")
    src = edit(src, body, """                {
                    row_tg::MirrorWindow scope(tg_view, T);
""" + "".join("    " + l for l in body.splitlines(keepends=True)) + """                    scope.complete();
                }
""")
    marker = "            if (dec_timing && dec_windows > 0) {"
    check(src.index("if (!ver.wait_commit(err))", begin) < src.index(marker, begin), "commit join")
    return edit(src, marker, """            if (mirror_turn)
                tg_mirror.end(!cancelled && std::strcmp(finish, "cancel") != 0);
""" + marker)


def images():
    return {
        ARENA.name: dispatch(),
        GEN.name: entry(),
        "sweep.cpp": reserve_build.render(),
        "late_prefill.hpp": reserve_build.OBSERVE.read_text(),
        **{p.name: p.read_text() for p in HEADERS},
    }


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    check((BASE / pp_link.QSA.name).read_text() == sources()[pp_link.QSA], "packed QSA")
    check(digest(BASE / "verify.cpp") ==
          "8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a", "verifier")


def identity(work, revision, products):
    validate()
    unit.identity(work, revision, products, FILES)
    expected = images()
    check(work != CAPACITY and set(products) == set(expected) |
          {"generate.o", "expert_source.o", "sweep.o", "strata"}, "TG image set")
    check(all((work / name).read_text() == src for name, src in expected.items()), "TG sources")


def build():
    from engine import PREFILL

    validate()
    generated = images()
    original = sources()
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    link = shlex.split(lines[-1])[2:-2]
    check(GEN in original and ARENA in original and
          link[link.index("-o") + 1] == "strata" and link.count("libstrata_engine.a") == 2, "G25 link")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    where = link.index("libstrata_engine.a")
    work = Path(tempfile.mkdtemp(prefix="strata-row-mirror-"))
    print(sys.argv[1], work, flush=True)
    for name, src in generated.items():
        (work / name).write_text(src)
    objects = [BASE / "engine_host.o", BASE / "engine_device.o", work / "sweep.o"]
    objects += [(work if path in (GEN, ARENA) else BASE) / (path.stem + ".o") for path in original]
    check(len(set(objects)) == len(objects), "duplicate object")
    link[link.index("-o") + 1] = work / "strata"
    environment = env()
    compiled = {}

    def checked():
        check(images() == generated and
              all((work/name).read_text() == src for name, src in generated.items()), "mirror input drift")
        check(all(digest(obj) == value for obj, value in compiled.items()), "mirror object drift")

    for path, name in ((GEN, GEN.name), (ARENA, ARENA.name), (PREFILL, "sweep.cpp")):
        checked()
        (flags,) = [shlex.split(s) for s in lines if s.endswith(" -c " + str(path))]
        extra = ["-iquote", path.parent]
        if name == "sweep.cpp":
            extra = ["-ffp-contract=off", "-idirafter", ROOT / "include",
                     "-iquote", HERE, "-iquote", HERE.parent / "row_int",
                     "-iquote", ROOT / "include/strata/sycl"]
        src = work / name
        obj = src.with_suffix(".o")
        check(objects.count(obj) == 1, "host substitute")
        print(command(flags[:flags.index("-MD")] + extra + ["-o", obj, "-c", src],
                      BUILD, environment, 900), flush=True)
        compiled[obj] = digest(obj)
    # Compiler output paths and device build IDs need not be reproducible.
    # The rebuilt object is pinned independently with the final executable.
    check(digest(work / "sweep.cpp") ==
          "ddb7292ad13e8d9c2b70b819b4355903988a23924f109cb8c4b4be8eb0117c84" and
          digest(work / "late_prefill.hpp") ==
          "c8ae11967d11c4f3f3fc8d494483510e756669635af19fe75c08b2adc2aa3a77", "PP observer source")
    validate()
    checked()
    print(command(link[:where] + objects + link[where:], BUILD, environment, 900), flush=True)
    validate()
    checked()
    print(json.dumps(manifest(work)), flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
