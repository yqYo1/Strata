"""Observe the PP routing download without additional device operations."""
from pathlib import Path
import sys

from row_pp import tc_build
from capture import check


def render(route):
    (path,text),=((path,text) for path,text in route.sources().items() if path.name=="prefill.cpp")

    def insert(anchor,addition):
        nonlocal text
        check(text.count(anchor)==1,anchor)
        text=text.replace(anchor,addition+"\n"+anchor)

    insert("        auto lm_experts = [&](int64_t l) -> bool {",r'''
        const char* route_path=std::getenv("STRATA_ROW_PP_SNAPSHOT");
        if (!route_path || !row_trial || W_mw!=n || n<1 || n>2048 ||
            L!=40 || K!=8 || NEr!=256 || T_c!=1024 || mw_pos0!=28)
            throw std::runtime_error("PP snapshot scope");
        std::vector<uint32_t> route_words(size_t(L)*W_mw*K*2);
        int route_layers=0;''')
    insert("            if (on_routes) on_routes(l, m.lm.ids_host, rows);",r'''
            if (l!=route_layers || l>=L || rows!=W_mw*K)
                throw std::runtime_error("PP snapshot order");
            auto* dst=route_words.data()+size_t(l)*rows*2;
            std::memcpy(dst,m.lm.ids_host,rows*sizeof(uint32_t));
            std::memcpy(dst+rows,m.lm.w_host,rows*sizeof(uint32_t));
            ++route_layers;
            for (int64_t j=0;j<rows;++j) {
                const uint32_t bits=dst[rows+j];
                if (dst[j]>=256 || (bits>0x3f800000u && bits!=0x80000000u)) {
                    std::fprintf(stderr,"PPINVALID layer=%d row=%d rank=%d id=%u bits=%08x\n",
                                 int(l),int(j/K),int(j%K),dst[j],bits);
                    throw std::runtime_error("invalid PP route");
                }
            }''')
    insert("        if (ledger) ledger->report();",r'''
        if (route_layers!=L) throw std::runtime_error("PP snapshot depth");
        auto* output=std::fopen(route_path,"wbx");
        if (!output) throw std::runtime_error("PP snapshot open");
        const auto wrote=std::fwrite(route_words.data(),sizeof(uint32_t),route_words.size(),output);
        if (std::fclose(output)!=0 || wrote!=route_words.size())
            throw std::runtime_error("PP snapshot write");''')
    return {path:text}


def guard(service):
    for path,ref in ((Path(__file__),sys.argv[1]),(Path(tc_build.__file__),service.TC_REV)):
        name=path.resolve().relative_to(service.ROOT)
        check(service.git(service.ROOT,"show",f"{ref}:{name}")==path.read_bytes(),name)
    service.verify()


def build(service):
    # Reuse the pinned compile/link procedure in this one-shot build process.
    tc_build.guard=guard
    tc_build.render=render
    tc_build.build(service)
