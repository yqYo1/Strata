"""Decode-only use of the unreachable high rows of the 1M FP32 index."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from capture import BUILD, check, command, digest, env

HERE = Path(__file__).resolve().parent

START = r'''
            row_tg::reach::Report reach_report;
            const bool observe_reach = std::getenv("STRATA_ROW_REACH") != nullptr;
            row_tg::Tail extra_cache;
            const char* tail_mode = std::getenv("STRATA_ROW_TG_TAIL");
            if (!tail_mode || !*tail_mode || tail_mode[1] ||
                *tail_mode<'0' || *tail_mode>'7' ||
                (*tail_mode>='6' && (o.adapt_async || ajob || sycl_mirror_adapt())) ||
                !row_policy.automatic || !row_engine::active() || multi_gpu || piped ||
                srcp!=&arena_src || !d_res || host_res.size()!=40*256 ||
                drive.d.pcie_num || std::getenv("STRATA_ROW_ROUTE_FILE") ||
                strata::core::qsa_shapes(g).idx_dim!=128 ||
                strata::core::qsa_shapes(g).idx_block!=4)
                throw std::logic_error("decode tail scope");
            const bool tail_audit = std::getenv("STRATA_ROW_CHECK_COPY") != nullptr;
            const bool short_test = *tail_mode=='2' || *tail_mode=='7';
            if (short_test && !tail_audit) throw std::logic_error("test cutoff");
            const int tail_end = short_test ? 32848 : row_tg::Tail::cutoff;
            namespace tg_copy = strata::sycl_backend::native_copy;
            std::unique_ptr<tg_copy::NativeCopyList> transfers;
            const bool incremental = *tail_mode>='2' && *tail_mode<='4';
            long long fill_us = 0, clear_us = 0;
            auto release_tail = [&] {
                const auto start = Clock::now();
                if (!ver.wait_commit(err)) throw std::runtime_error(err);
                extra_cache.publish(*main_stream,transfers.get(),tail_audit);
                transfers.reset();
                extra_cache.clear(*main_stream);
                clear_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
            };
'''

WINDOW = r'''
                // Called after prior swaps land, before verification starts.
                // Allow the first 16 windows to complete without a cold upload.
                ++extra_cache.windows;
                const bool covered = row_tg::Tail::covers(p,T,tail_end);
                if (!covered && extra_cache.filled) release_tail();
                if (covered && extra_cache.windows==17 && *tail_mode!='0') {
                    const auto start = Clock::now();
                    if (!ver.wait_commit(err)) throw std::runtime_error(err);
                    extra_cache.prepare(ss,arena_src,profile,strata::kernels::cpu::expert_layout(),
                                        host_res.data());
                    if (extra_cache.filled && *tail_mode!='1') {
                        auto config = tg_copy::copy_config(*main_stream,1);
                        config.flags |= ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
                        transfers = std::make_unique<tg_copy::NativeCopyList>(
                            sycl::get_native<tg_copy::backend>(main_stream->get_context()),
                            sycl::get_native<tg_copy::backend>(main_stream->get_device()),config);
                        for (const auto& copy : extra_cache.copies)
                            transfers->validate_endpoints(*main_stream,copy.to,copy.from);
                    }
                    fill_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
                }
                if (extra_cache.filled && extra_cache.visible < row_tg::Tail::count) {
                    const auto start = Clock::now();
                    // A new batch cannot enter the verifier plan until the next window.
                    extra_cache.publish(*main_stream,transfers.get(),tail_audit);
                    extra_cache.issue(*main_stream,transfers.get(),incremental ? 4 : row_tg::Tail::count);
                    if (!incremental) extra_cache.publish(*main_stream,transfers.get(),tail_audit);
                    else if (*tail_mode=='4') transfers->wait();
                    fill_us += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
                }
                if (extra_cache.filled && extra_cache.visible) {
                    ++extra_cache.active;
                    row_tg::Tail::live = &extra_cache;
                }
                {
                row_tg::reach::Window observe(observe_reach ? &reach_report : nullptr);
'''

FINISH = r'''
            if (extra_cache.filled) release_tail();
            std::fprintf(stderr,"ROWBATCH %d %d\n",extra_cache.submitted,extra_cache.visible);
            std::fprintf(stderr,"ROWTAIL %c %d %d %lld %lld %d %lld %lld\n",*tail_mode,
                         extra_cache.windows,extra_cache.active,extra_cache.bytes,
                         extra_cache.hits,tail_end,fill_us,clear_us);
'''

HIT = r'''                } else if (row_tg::Tail::live && d.layers>=0 && d.layers<40 &&
                           d.n_expert==256 && row_tg::Tail::live->records[d.layers*256+e]) {
                    // Normal residency takes precedence even after a swap.
                    // The doorbell can still publish a redundant host input.
                    kd = 0;
                    ptr = reinterpret_cast<unsigned long long>(row_tg::Tail::live->records[d.layers*256+e]);
                    ++row_tg::Tail::live->hits;
'''


def render(route):
    sources = {path.name: (path,text) for path,text in route.sources().items()}
    result = {}
    for name, changes in {
        "generate.cpp": [
            ("            const Clock::time_point d0 = Clock::now();", "", START),
            ("                if (!ver.run(T, window.data(), p, win_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {", WINDOW, ""),
            ("                int32_t fol_tgt[16];", "                }\n                row_tg::Tail::live = nullptr;\n", ""),
            ("            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();", FINISH,
             "\n            if (observe_reach) reach_report.print();"),
        ],
        "verify.cpp": [],
        "expert_source.cpp": [
            ("                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {", HIT, ""),
        ],
    }.items():
        path,text = sources[name]
        for anchor,before,after in changes:
            check(text.count(anchor)==1,(name,anchor))
            text = text.replace(anchor,before+anchor+after)
        if name == "generate.cpp":
            # Only serial decode passes a view. The adaptation thread joins
            # before the next publish or release. Both reserved modes wait
            # for the entire list before exposing the view.
            for old,new in (
                ("int limit = -1, bool grouped = false) -> bool",
                 "int limit = -1, bool grouped = false, const row_tg::Tail* reserved = nullptr) -> bool"),
                ("if (r[e] < 0) { if (u[e] >= 2.0f && !(peer.valid()",
                 "if (r[e] < 0) { if (u[e] >= 2.0f && !(reserved && reserved->records[l*256+e]) && !(peer.valid()"),
                ("adapt_ok = adapt(u, row_limit, row_policy.automatic);",
                 "adapt_ok = adapt(u, row_limit, row_policy.automatic, "
                 "*tail_mode>='6' && extra_cache.filled ? &extra_cache : nullptr);"),
            ):
                check(text.count(old)==1,old)
                text=text.replace(old,new)
            text = '#include "strata/sycl/native_copy_list.hpp"\n#include <memory>\n' + text
        if name == "verify.cpp":
            start = text.index("bool Verifier::run(int T,")
            end = text.index('trace_ev("SYNC",',start)
            body = text[start:end]
            for old,new in (
                ("        const Clock::time_point a = Clock::now();\n        auto last_flush = a;",
                 "        const auto reach_start = row_tg::reach::current ? row_tg::reach::cpu_ns() : 0;\n"
                 "        const Clock::time_point a = Clock::now();\n        auto last_flush = a;"),
                ('        if (g_trace) trace_ev("RANG",',
                 '        const auto reach_cpu = row_tg::reach::current ? row_tg::reach::cpu_ns()-reach_start : 0;\n'
                 '        if (g_trace) trace_ev("RANG",'),
                ("        ms_pool += ms_since(b);",
                 "        const double served_ms=ms_since(b);\n        ms_pool += served_ms;\n"
                 "        if (row_tg::reach::current) row_tg::reach::record(T,l,G,b-a,reach_cpu,served_ms);"),
            ):
                check(body.count(old)==1,old)
                body=body.replace(old,new)
            text=text[:start]+body+text[end:]
        if name != "verify.cpp":
            text = '#include "' + str(HERE/"tail.hpp") + '"\n' + text
        if name != "expert_source.cpp":
            text = '#include "' + str(HERE/"reach.hpp") + '"\n' + text
        result[path] = text
    return result


def guard(service, rev):
    for path in (HERE/"tail.hpp", HERE/"reach.hpp", HERE/"index_tail.py",
                 service.ROOT/"include/strata/sycl/native_copy_list.hpp",
                 service.ROOT/"include/strata/sycl/checked_cleanup.hpp"):
        rel = str(path.relative_to(service.ROOT))
        check(service.git(service.ROOT, "show", rev+":"+rel)==path.read_bytes(), rel)


def build(service):
    rev = sys.argv[1]
    guard(service,rev)
    service.verify()
    route = service.route
    rendered = render(route)
    lines = subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    objects = [route.WORK/"engine_host.o", route.WORK/"engine_device.o", Path(service.BCS)/"sweep.o"]
    objects.extend(route.WORK/(p.stem+".o") for p in route.sources() if p not in rendered)
    work = Path(tempfile.mkdtemp(prefix="strata-row-tail-"))
    print(rev,work,flush=True)
    environment = env()
    hashes = {}
    for path,text in rendered.items():
        flags, = [shlex.split(s) for s in lines if s.endswith(" -c "+str(path))]
        src = work/path.name
        src.write_text(text)
        obj = src.with_suffix(".o")
        command(flags[:flags.index("-MD")]+["-idirafter",service.ROOT/"include",
                "-iquote",path.parent,"-o",obj,"-c",src],BUILD,environment,900)
        objects.append(obj)
        hashes[obj] = digest(obj)
        print("compiled",path.name,flush=True)
    link[link.index("-o")+1] = work/"strata"
    for phase in ("link","finish"):
        guard(service,rev)
        service.verify()
        for path,text in render(route).items():
            check((work/path.name).read_text()==text,path.name)
        check(all(digest(obj)==sha for obj,sha in hashes.items()),"changed object")
        if phase=="link":
            command(link[:at]+objects+link[at:],BUILD,environment,900)
    print(json.dumps(route.manifest(work)),flush=True)
