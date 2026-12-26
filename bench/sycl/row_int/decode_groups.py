"""Specialize only the private serial Decode exchange in the G25 build."""
from capture import check


def render(text):
    start=text.index("auto adapt = [&](const std::vector<float>& usage_snap, int limit")
    end=text.index("            return true;\n        };",text.index("if (!swaps.empty()) dpct::sync_barrier",start))
    body=text[start:end]

    def change(before,after,n=1):
        nonlocal body
        check(body.count(before)==n,before)
        body=body.replace(before,after)

    change("int limit = -1)", "int limit = -1, bool grouped = false)")
    change("struct Swap { float gain; int32_t layer, in, out; };", """
            const bool eligible=!(g.n_layers!=40 || g.n_expert!=256 || usage_snap.size()!=10240 ||
                host_res.size()!=10240 || !row_engine::active() || sycl_mirror_adapt() ||
                src.complement_ready() || (srcp!=&arena_src && srcp!=&src) ||
                multi_gpu || !stages.empty() || peer.valid() || drive.d.remote_count ||
                remote_opt || ep_cache || adapt_fence || kvg.on || xcache.segmented() || !xcache.slot_offsets() ||
                xcache.slots()!=xcache.full_slots());
            const auto* setting=std::getenv("STRATA_ROW_GROUPED_SLOTS");
            if (grouped && setting && std::string(setting)!="0" && std::string(setting)!="1")
                return false;
            grouped=grouped && eligible && (!setting || setting[0]=='1');
            struct Swap { float gain; int32_t layer, in, out, victim_layer=layer; };""")
    loop="            for (int64_t l = 0; l < g.n_layers; ++l) {"
    loop="            std::vector<std::pair<float, int32_t>> cand, vict;\n"+loop
    check(body.count(loop)==1,"exchange layer loop")
    body=body.replace(loop,"""            std::vector<std::pair<float, int32_t>> cand, vict;
            row_engine::ExchangeGroups groups;
            if(grouped) groups.init(strata::kernels::cpu::expert_layout());
            for (int64_t ix=0; ix<g.n_layers; ++ix) {
                const int64_t l=grouped ? groups.order[ix] : ix;""",1)
    change("                cand.clear();\n                vict.clear();","""
                if (!grouped || groups.first(ix)) {
                    cand.clear();
                    vict.clear();
                }
                const int base=grouped ? int(l)*256 : 0;""")
    change("cand.emplace_back(u[e], e);","cand.emplace_back(u[e], base+e);")
    change("vict.emplace_back(u[e], e);","vict.emplace_back(u[e], base+e);")
    change("if (cand.empty() || vict.empty()) continue;","""if (grouped && !groups.last(ix)) continue;
                if (cand.empty() || vict.empty()) continue;""")
    change("swaps.push_back({cand[i].first", """if (grouped) {
                        const int in=cand[i].second, out=vict[i].second;
                        swaps.push_back({cand[i].first-vict[i].first,in/256,in%256,out%256,out/256});
                    } else swaps.push_back({cand[i].first""")
    change("s.layer * g.n_expert + s.out", "s.victim_layer * g.n_expert + s.out",4)
    change("srcp->prefetch(s.layer, s.out);","srcp->prefetch(s.victim_layer, s.out);",2)
    change("            static const bool decode_swaps", """
            if (grouped) {
                const auto* off=xcache.slot_offsets();
                const auto& layout=strata::kernels::cpu::expert_layout();
                for (const auto& s:swaps) {
                    const int slot=host_res[s.victim_layer*256+s.out];
                    if (slot<0 || slot>=xcache.slots() || host_res[s.layer*256+s.in]>=0)
                        return false;
                    const uint64_t end=slot+1<xcache.slots() ? off[slot+1] : xcache.bytes();
                    const auto size=layout.blob_bytes(s.layer);
                    if (size<=0 || layout.blob_bytes(s.victim_layer)!=size ||
                        end<=off[slot] || end>uint64_t(xcache.bytes()) ||
                        end-off[slot]!=uint64_t(size)) return false;
                }
            }
            static const bool decode_swaps""")
    change('                    std::fprintf(stderr, "Q4 swap ',r'''                    std::fprintf(stderr,"ROWVICTIM %d\n",int(s.victim_layer));
                    std::fprintf(stderr, "Q4 swap ''')
    text=text[:start]+body+text[end:]
    call="adapt_ok = adapt(u, row_limit);"
    check(text.count(call)==1,call)
    text=text.replace(call,"adapt_ok = adapt(u, row_limit, row_policy.automatic);")
    text,marker,other=text.partition("        auto apply_pending = [&](bool wait) {")
    check(marker,"non-server generator boundary")
    for anchor,replacement in (
        ("        auto apply_pending = [&](bool wait, DecodeExchange", """
        if (row_engine::active() && std::getenv("STRATA_ROW_PREFILL_CACHE") &&
            (kvg.on || xcache.segmented()))
            throw std::logic_error("row ownership requires a fixed slot table");
        row_engine::SlotOwners row_owners(xcache,row_engine::active() &&
            std::getenv("STRATA_ROW_PREFILL_CACHE") && g.n_layers==40 && g.n_expert==256 &&
            !multi_gpu && !o.adapt_async && !o.batch && !sycl_mirror_adapt(),
            strata::kernels::cpu::expert_layout());
        auto apply_pending = [&](bool wait, DecodeExchange"""),
        ("                host_res[(size_t) i] = slot;\n                srcp->release(",
         "                row_owners.publish(slot,i);\n                host_res[(size_t) i] = slot;\n                srcp->release("),
        ("            strata::uc_probe(\"after-request\");",r'''            strata::uc_probe("after-request");
            if (std::getenv("STRATA_ROW_MIXED_AUDIT")) {
                std::fflush(stderr);
                std::puts("ROWEND");
                std::fflush(stdout);
            }''')):
        check(text.count(anchor)==1,anchor)
        text=text.replace(anchor,replacement)
    return text+marker+other
