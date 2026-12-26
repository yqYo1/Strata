"""Decode-only use of the unreachable high rows of the 1M FP32 index."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from capture import BUILD, SOURCE, check, command, digest, env

HERE = Path(__file__).resolve().parent
SELECT = SOURCE/"engine/sycl/src/kernels/cuda/qsa_select.dp.cpp"
GR = SELECT.with_name("fused_gr.dp.cpp")
HC = HERE.parent/"row_hc"

DOWN = r"""
    static_assert(D==8192 && LR==256 && GRS_ROWS==260 && GRS_SLICES==64);
    auto* capture=row_tg::selector::active;
    if (capture && capture->down_layer>=0) {
        const auto* bank=row_hc::live;
        const int matrix=2*(capture->down_count%2);
        if (!bank || E!=m.T || !m.xn || !m.part2 || capture->down_count/2!=capture->down_layer)
            throw std::logic_error("HC down dispatch");
        for (int t=0; t<E; ++t)
            if (m.a[t].w_down!=bank->tg+matrix*row_hc::prefill::elements)
                throw std::logic_error("HC down view");
        auto* src=bank->layer(capture->down_layer).matrix[matrix];
        st->parallel_for(sycl::nd_range<1>(GRS_SLICES*24,8),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL {
            const int id=int(it.get_global_id(0)), sl=id/24, tile=id%24;
            if (tile<16)
                row_hc::decode::down_tile<E,true,GRS_ROWS,kFusedGrMaxT>(
                    src,nullptr,m.xn,m.part2,sl*16+tile);
            else if (tile==16) gf_down_2d<E>(m,sl,tile);
        });
        ++capture->down_count;
        return;
    }
"""

UP = r"""
    static_assert(D==8192 && LR==256);
    if constexpr (E>=1 && E<=4) {
        auto* capture=row_tg::selector::active;
        if (capture && capture->up_layer>=0) {
            const auto* bank=row_hc::live;
            const int matrix=2*(capture->up_count%2)+1;
            if (!bank || E!=m.T || !m.xn || capture->up_count/2!=capture->up_layer)
                throw std::logic_error("HC up dispatch");
            row_hc::decode::Inputs<E> inputs;
            for (int t=0; t<E; ++t) {
                if (!m.a[t].lo || m.a[t].w_up!=bank->tg+matrix*row_hc::prefill::elements)
                    throw std::logic_error("HC up view");
                inputs.row[t]=m.a[t].lo;
            }
            auto* src=bank->layer(capture->up_layer).matrix[matrix];
            row_hc::decode::split_up<E,true>(*st,src,nullptr,inputs,m.xn);
            ++capture->up_count;
            return;
        }
    }
"""

START = r'''
            const char* select_mode = std::getenv("STRATA_ROW_TG_SELECT");
            if (select_mode && (*select_mode<'0' || *select_mode>'7' || select_mode[1] ||
                kvg.on || std::getenv("STRATA_SCORES_MULTI") || std::getenv("STRATA_QSA_EARLY_EXIT") ||
                std::getenv("STRATA_TOPK_OLD") || std::getenv("STRATA_QSA_TOPK_SCAN") ||
                std::getenv("STRATA_QSA_SCORES_TRANSPOSED")))
                throw std::logic_error("decode selector configuration");
#if defined(STRATA_Q4_CONTEXT_GATE)
            if (fill_context) select_mode = nullptr;
#endif
            const int decode_select = select_mode ? *select_mode-'0' : -1;
            row_tg::reach::Report reach_report;
            const bool observe_reach = std::getenv("STRATA_ROW_REACH") != nullptr;
            row_tg::Tail extra_cache;
            const char* tail_mode = std::getenv("STRATA_ROW_TG_TAIL");
            if (!tail_mode || !*tail_mode || tail_mode[1] ||
                *tail_mode<'0' || *tail_mode>'9' ||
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
            // Count completed verification windows independently for each request.
            const int tail_warmup = *tail_mode>='8' ? 64 : 16;
            // Mode 9 keeps recently evicted main-cache entries out of the
            // auxiliary allocation. Snapshot actual ownership even on reuse.
            std::array<bool,row_tg::Tail::entry_count> initial_slots;
            const bool trace_rank = std::getenv("STRATA_ROW_TAIL_RANK") != nullptr;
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
                ++extra_cache.windows;
                if (*tail_mode=='9' && extra_cache.windows==1)
                    for (int id=0; id<row_tg::Tail::entry_count; ++id)
                        initial_slots[id] = host_res[id]>=0;
                if (trace_rank && (extra_cache.windows==1 || extra_cache.windows==17 ||
                                   extra_cache.windows==65)) {
                    std::string owners;
                    for (int id=0; id<row_tg::Tail::entry_count; ++id)
                        owners += host_res[id]>=0 ? '1' : '0';
                    std::fprintf(stderr,"ROWMAIN %d %s\n",extra_cache.windows,owners.c_str());
                }
                const bool covered = row_tg::Tail::covers(p,T,tail_end);
                if (!covered && extra_cache.filled) release_tail();
                if (covered && extra_cache.windows==tail_warmup+1 && *tail_mode!='0') {
                    const auto start = Clock::now();
                    if (!ver.wait_commit(err)) throw std::runtime_error(err);
                    extra_cache.prepare(ss,arena_src,profile,strata::kernels::cpu::expert_layout(),
                                        host_res.data(),*tail_mode=='9' ? initial_slots.data() : nullptr);
                    if (trace_rank && extra_cache.filled) {
                        std::string selected;
                        for (const auto& copy : extra_cache.copies)
                            selected += " " + std::to_string(copy.id);
                        std::fprintf(stderr,"ROWPICKS%s\n",selected.c_str());
                    }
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
                row_tg::selector::Capture select_tg(decode_select);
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


def decode_prefix_scans(text):
    """Wide top-k. Retain original PP and the full-group scan control."""
    def change(before,after):
        nonlocal text
        check(text.count(before)==1,before)
        text=text.replace(before,after)

    change("class qsa_topk_wide_scan_k;", """class qsa_topk_wide_scan_k;
template<int Mode> class decode_prefix_scan_k;""")
    change("template <bool SCAN = false>", "template <bool SCAN = false, int Decode = 0>")
    # The first subgroup covers the descending histogram in 32 ranges.
    # Exactly one nonempty range contains the desired cell rank.
    change("        if constexpr (SCAN) {", """        if constexpr (Decode & 1) {
            if (warp == 0) {
                const auto sg = item_ct1.get_sub_group();
                int bins[8], total = 0;
#pragma unroll
                for (int j=0; j<8; ++j) {
                    bins[j] = hist[0][255-8*lane-j];
                    total += bins[j];
                }
                int before = above + sycl::exclusive_scan_over_group(sg,total,sycl::plus<int>());
                if (before < width && before+total >= width) {
                    int digit = 255-8*lane;
#pragma unroll
                    for (int j=0; j<7; ++j) {
                        if (before+bins[j] >= width) break;
                        before += bins[j];
                        --digit;
                    }
                    s_digit = digit;
                    s_above = before;
                }
            }
        } else if constexpr (SCAN) {""")
    # Strictly greater entries never consume the tie budget. Clipping
    # the cumulative tied count equals summing clipped per-warp takes.
    marker="    if (t == 0) {                                     // per warp: the selected cells"
    change(marker, """    if constexpr (Decode & 2) {
        static_assert(TK_T == 1024);
        if (warp == 0) {
            const auto sg = item_ct1.get_sub_group();
            const int g_before = sycl::exclusive_scan_over_group(sg,int(s_gt[lane]),sycl::plus<int>());
            const int e_before = sycl::exclusive_scan_over_group(sg,int(s_eq[lane]),sycl::plus<int>());
            s_gt[lane] = g_before + sycl::min(e_before,eq_budget);
            s_eq[lane] = e_before;
        }
    } else """+marker.lstrip())
    start=text.index("        strata::kprof::kp",text.index("&& row_tg::selector::scan(topk_scan_on())"))
    end=text.index("        return;",start)
    launch=text[start:end]
    check("block_topk_wide_kernel<true>" in launch and launch.count("qsa_topk_wide_scan_k")==1,"wide scan")
    cases=[]
    for n in range(1,4):
        body=launch.replace("qsa_topk_wide_scan_k",f"decode_prefix_scan_k<{n}>").replace(
            "block_topk_wide_kernel<true>",f"block_topk_wide_kernel<true,{n}>")
        cases.append(f"        case {n}:\n"+body+"            break;\n")
    return text[:start]+"""        auto* capture=row_tg::selector::active;
        const int path=capture && capture->mask>=4 ? capture->mask-4 : 0;
        switch (path) {
"""+''.join(cases)+"        default:\n"+launch+"        }\n"+text[end:]


def render(route):
    from row_hc import render as hc, wide
    sources = {path.name: (path,text) for path,text in route.sources().items()}
    sources[SELECT.name] = SELECT, SELECT.read_text()
    sources[GR.name] = GR, wide.render(GR.read_text())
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
        "prefill.cpp": [],
        SELECT.name: [],
        GR.name: [("template<int E>void gp_launch_compute_pair(dpct::queue_ptr st,GrMulti m){","",UP),
                  ("template<int E>void gf_launch_down_2d(dpct::queue_ptr st,GrMulti m){","",DOWN)],
        "expert_source.cpp": [
            ("                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {", HIT, ""),
        ],
    }.items():
        path,text = sources[name]
        for anchor,before,after in changes:
            check(text.count(anchor)==1,(name,anchor))
            text = text.replace(anchor,before+anchor+after)
        if name == GR.name:
            marker='#include <sycl/ext/intel/experimental/esimd/math.hpp>'
            check(text.count(marker)==1,marker)
            text=text.replace(marker,marker+f'\n#include "{HC}/storage.hpp"\n#include "{HC}/decode.hpp"')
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
            # exec_nr_ is unused for a permanently nonresident stage.
            # Keep exec_ for PP and reuse the verifier's graph destruction.
            key="ar_off_ ? exec_nr_[T] : exec_[T]"
            check(text.count(key)==2,key)
            text=text.replace(key,"(ar_off_ || row_tg::selector::active) ? exec_nr_[T] : exec_[T]")
            prefix,text=text.split("bool Verifier::capture(int T,",1)
            for old,new in (
                ("    if (!capture(T, err) || !capture_commit(err)) return false;",
                 """    if (row_tg::selector::active &&
                    (all_resident_ || ar_off_ || ep_on() || batch_rec_ || device_plan_ ||
                     g_stepped || verify_eager_on() || split_ || lb_!=0 || le_!=40 ||
                     max_blocks_!=262146 || !row_engine::active())) {
                    err="unsupported serial decode graph";
                    return false;
                }
"""),
                ("    const bool ok = record_window(T, cs_, rerr);",
                 r"""    if (row_engine::active()) {
        const auto* tg=row_tg::selector::active;
        const int mode=tg ? tg->mask : -1;
        std::fprintf(stderr,"ROWGRAPH %d %d\n",T,mode);
    }
"""),
            ):
                check(text.count(old)==1,old)
                text=text.replace(old,new+old)
            recorded="    const bool ok = record_window(T, cs_, rerr);"
            text=text.replace(recorded,recorded+r"""
    if (const auto* tg=row_tg::selector::active) {
        const char* direct=std::getenv("STRATA_ROW_HC_UP");
        if (const char* down=std::getenv("STRATA_ROW_HC_DOWN")) {
            std::fprintf(stderr,"ROWHCDOWN %d %d\n",T,tg->down_count);
            if (tg->down_count!=((*down=='2' || (T<=4 && *down=='1')) ? 80 : 0))
                throw std::logic_error("HC down coverage");
        }
        if (direct) {
            std::fprintf(stderr,"ROWHCUP %d %d\n",T,tg->up_count);
            if (tg->up_count!=((*direct=='2' || (T<=4 && *direct=='1')) ? 80 : 0))
                throw std::logic_error("HC direct coverage");
        }
    }
    if (const auto* tg=row_tg::selector::active)
        std::fprintf(stderr,"ROWSELECT %d %d %d %d\n",T,tg->mask,tg->scores,tg->scans);""")
            text=prefix+"bool Verifier::capture(int T,"+text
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
        if name == SELECT.name:
            for old,new in (
                ("scores_transposed_on() && early","early && row_tg::selector::transposed(scores_transposed_on())"),
                ("topk_scan_on() && (reach > fit || (turing_wide && counted && reach > 22528))",
                 "(reach > fit || (turing_wide && counted && reach > 22528)) && row_tg::selector::scan(topk_scan_on())"),
            ):
                check(text.count(old)==1,old)
                text=text.replace(old,new)
            text = decode_prefix_scans(text)
        if name in ("generate.cpp","expert_source.cpp"):
            text = '#include "' + str(HERE/"tail.hpp") + '"\n' + text
        if name in ("generate.cpp","verify.cpp"):
            text = '#include "' + str(HERE/"reach.hpp") + '"\n' + text
        if name != "expert_source.cpp":
            text = '#include "' + str(HERE/"selector.hpp") + '"\n' + text
        result[path] = hc.render(name,text)
    return result


def guard(service, rev):
    check(digest(SELECT)=="247bd9f9113d90b30d1067bc24480acf4bc7fddad49f77b1b0e4e7a47e1c7157",
          "G25 selector")
    hc = HERE.parent/"row_hc"
    check(digest(GR)=="b0a5e57477b1e488e130bb77bd5e240c5d1ea847d00223385d61c49ecded81cc","G25 HC")
    for path in (hc/"interval.hpp",hc/"scheduler.hpp",hc/"wide.py",hc/"render.py",hc/"prefill.hpp",hc/"storage.hpp",hc/"owner.hpp",hc/"decode.hpp",
                 HERE/"tail.hpp", HERE/"reach.hpp", HERE/"selector.hpp", HERE/"index_tail.py",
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
