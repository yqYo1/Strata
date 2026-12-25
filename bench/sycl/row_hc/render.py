"""Bind the compact HC bank only in the serial G25 row-v1 trial."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

START = r'''
    const char* hc_mode = std::getenv("STRATA_ROW_HC_BANK");
    const bool hc_bank = hc_mode && std::string(hc_mode)=="1";
    if (hc_mode && ((!hc_bank && std::string(hc_mode)!="0") ||
            !o.serve || o.batch || !o.layer_split.empty() || o.peer_device>=0 ||
            o.remote_expert_opt || o.keep_canonical || o.no_fused_gr || !native_pack ||
            o.ep_device>=0 || o.spec_split || o.pipeline_windows>0 || o.vision ||
            std::getenv("STRATA_VERIFY_EAGER") || std::getenv("STRATA_VERIFY_STEPPED") ||
            std::getenv("STRATA_PRIVATE_GR_SOA_CACHE") ||
            o.max_context!=1048576 || !row_engine::active() ||
            o.native_dense_gguf.size()!=1 || o.draft!="dflash2" ||
            !std::getenv("STRATA_ROW_TG_SELECT") || std::getenv("STRATA_HC_Q8")))
        throw std::runtime_error("unsupported HC storage configuration");
    row_hc::Owner hc_owner(dpct::get_in_order_queue());
    uint64_t hc_original=0;
    if (hc_mode && !strata::core::WeightTable::pool_bytes(o.pack,hc_original,err,&skip))
        throw std::runtime_error(err);
    if (hc_bank) row_hc::Owner::skip(skip);
'''

LOAD = r'''
    if (hc_mode) {
        if (hc_original != pool_bytes + (hc_bank ? (640ull<<20) : 0ull))
            throw std::runtime_error("HC canonical accounting");
        if (hc_bank) hc_owner.load(o.native_dense_gguf.front(),wt);
        std::fprintf(stderr,"ROWHCPOOL %llu %llu\n",
            (unsigned long long)hc_original,(unsigned long long)pool_bytes);
    }
'''

VERIFY = r'''
        row_hc::Views hc_views[2];
        bool hc_direct = false, hc_down = false;
        if (row_hc::live) {
            const bool tg = row_tg::selector::active != nullptr;
            if (grp!=0 || tb!=0 || te!=T || batch_rec_ || split_ || lb_!=0 || le_!=40)
                throw std::logic_error("HC storage requires one serial group");
            if (tg) {
                const char* mode = std::getenv("STRATA_ROW_HC_UP");
                hc_direct = mode && (*mode=='2' || (T<=4 && *mode=='1'));
                const char* down = std::getenv("STRATA_ROW_HC_DOWN");
                hc_down = down && (*down=='2' || (T<=4 && *down=='1'));
                row_hc::decode::prepare_layer(*cs,l,hc_direct,hc_down);
            }
            else row_hc::prefill::prepare_layer(*cs,l);
            if (l==0) std::fprintf(stderr,"ROWHCVERIFY %d %d\n",T,int(tg));
            for (int h=0;h<2;++h)
                hc_views[h].bind(wd[h],wu[h],tg ? row_hc::live->tg : row_hc::live->pp,h);
        }
'''


def render(name, text):
    def before(marker, code):
        nonlocal text
        if text.count(marker)!=1:
            raise ValueError((name,marker))
        text=text.replace(marker,code+marker)

    if name=="generate.cpp":
        before("    const std::set<std::string> skip_base = skip;", START)
        before('    strata::uc_probe("native-dense");',LOAD)
        before("            cpu_usage.mark();\n            const Clock::time_point d0 = Clock::now();",
               "            row_hc::decode::Scheduler hc_sched; hc_sched.snapshot(false);\n")
        marker="            cpu_usage.mark(); cpu_usage.report();"
        if text.count(marker)!=1:
            raise ValueError("HC TG end")
        text=text.replace(marker,"            cpu_usage.mark(); hc_sched.snapshot(true); cpu_usage.report();")
        return f'#include "{HERE}/owner.hpp"\n#include "{HERE}/scheduler.hpp"\n'+text
    if name=="verify.cpp":
        before("        // the previous layer's FFN write, folded into this layer's first read", VERIFY)
        before("            return fused_gr_read_multi(fa, n,", '''
            auto* hc = (hc_direct || hc_down) ? row_tg::selector::active : nullptr;
            if (hc) {
                if (hc->up_layer!=-1 || hc->down_layer!=-1 ||
                    (hc_direct && hc->up_count!=2*l+half) ||
                    (hc_down && hc->down_count!=2*l+half))
                    throw std::logic_error("HC capture order");
                if (hc_direct) hc->up_layer=l;
                if (hc_down) hc->down_layer=l;
            }
            struct Scope {
                row_tg::selector::Capture* capture;
                ~Scope() { if (capture) capture->up_layer=capture->down_layer=-1; }
            } hc_scope{hc};
''')
    elif name=="prefill.cpp":
        before("        auto lm_experts = [&](int64_t l) -> bool {", '''
        const char* early_mode=std::getenv("STRATA_ROW_HC_PP_EARLY");
        const bool early_hc=row_hc::live && row_trial && early_mode && *early_mode=='1';
        int prepared_hc=-1;
        row_hc::prefill::Interval hc_interval(*m.cs,early_hc);
''')
        before("            // The routing wait also completed all input copies on cs.", '''
            // All HC readers for l have completed. Enqueue the next weights
            // on the same in-order queue while the host groups routed rows.
            if (early_hc && l+1<L) {
                hc_interval.restore(l+1);
                prepared_hc=l+1;
            }
            hc_interval.begin_group(l);
''')
        before("                row_prefill_trial::begin(*row_trial, int(l), m.lm.x_ffn_h);",
               "                hc_interval.end_group(l);\n")
        before("        if (row_clock) row_clock->finish();","        hc_interval.report();\n")
        before('                workload_trace::Scope layer_trace("prefill.lm_layer", cs, W_mw);',
               '''                if (row_hc::live) {
                    if (!early_hc || l==0) hc_interval.restore(l);
                    else if (prepared_hc!=l) throw std::logic_error("HC PP preparation order");
                    if (early_mode && l==L-1) std::fprintf(stderr,"ROWHCEARLY %d\\n",prepared_hc);
                    if (l==0) std::fprintf(stderr,"ROWHCLM %lld\\n",(long long)W_mw);
                }
''')
        before('                // ---- the hyper-connection read of this half',
               '                if (row_hc::live && half==0) row_hc::prefill::prepare_layer(*m.cs,l);\n')
        marker='if (!wn || !wd || !wu || !wi) return false;'
        if text.count(marker)!=2:
            raise ValueError("HC readers")
        text=text.replace(marker, marker+'''
                row_hc::Views hc_views;
                if (row_hc::live) hc_views.bind(wd,wu,row_hc::live->pp,half);''')
    else:
        return text
    interval = f'#include "{HERE}/interval.hpp"\n' if name=="prefill.cpp" else ""
    return f'#include "{HERE}/storage.hpp"\n'+interval+text
