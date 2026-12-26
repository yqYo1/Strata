"""Measure immediate ordered accumulation of shorter Down outputs."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import bcs_build as bcs
from row_service import ROOT, check, git


HEADER = ROOT/"include/strata/sycl/qwen4_row_prefill.hpp"


def render():
    # Generate a private specialization, leaving all other users of the
    # reference product and the G25 binary's existing headers untouched.
    src = HEADER.read_text()
    start = src.index("template<bool down,bool six,int format=0>")
    split = src.index("template<int gate=0,int down=0,int wide=0>", start)
    product = src[start:split].replace("void byte_product(", "void slice_product(")
    signature = "float* output)"
    check(product.count(signature)==1, "Down signature")
    product = product.replace(signature, """float* output,
        int extent,const int* tok,int* last,Link* plan,Link* links,const float* dw,float* bank,
        const float* ref,int* bad,long long& heads,int& batches)""")
    at = product.index("    constexpr int reuse=4;")
    kernel = product[at:product.rindex("}")]
    size = "group.padded[group.count]/(8*reuse)*tasks"
    check(kernel.count(size)==2 and kernel.count("j=id/tasks")==1 and
          kernel.count("output+row*2048")==1, "Down traversal")
    kernel = kernel.replace(size,"(end-begin)/(8*reuse)*tasks").replace(
        "j=id/tasks","j=begin+id/tasks").replace("output+row*2048","output+(row-first)*2048")
    product = product[:at]+"""
    static_assert(down);
    const int total=group.padded[group.count], rows=group.offset[group.count];
    // Up to 8192 compact hits plus at most 31 padding rows per expert.
    int cuts[18]={}, parts=0;
    for(int begin=0;begin<total;begin+=extent) {
        int end=std::min(begin+extent,total), e=group.owner(end-1);
        int first=cuts[parts];
        int stop=std::min(group.offset[e+1],group.offset[e]+end-group.padded[e]);
        if(parts>=17 || stop<=first || stop>rows) throw std::runtime_error("Down cut");
        cuts[++parts]=stop;
        link_rows(stop-first,tok+first,last,plan+first);
    }
    if(cuts[parts]!=rows) throw std::runtime_error("Down coverage");
    batches+=parts;
    if(ref) for(int r=0;r<rows;++r) heads+=plan[r].token>=0;
    q.memcpy(links,plan,rows*sizeof(Link));
    for(int i=0;i<parts;++i) {
        int begin=i*extent, end=std::min(begin+extent,total);
        int first=cuts[i], n=cuts[i+1]-first;
"""+kernel+"""
        if(ref) q.parallel_for(sycl::range<1>(n*2048),[=](sycl::id<1> id) {
            auto j=id[0];
            if(!sycl::isfinite(output[j]) ||
               sycl::bit_cast<uint32_t>(ref[first*2048+j])!=sycl::bit_cast<uint32_t>(output[j]))
                sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(*bad).store(1);
        });
        accumulate<4>(q,n,links+first,dw+first,output,bank);
    }
}
"""
    wrapper = src[split:src.index("// Build disjoint forward chains", split)]
    wrapper = wrapper.replace("void grouped_bytes(", """void slice_bytes(
        int extent,const int* host,int* last,Link* plan,Link* links,const float* dw,float* acc,
        const float* ref,int* bad,long long& heads,int& batches,""")
    for args in ("true,false,down","true,true,wide"):
        name = "byte_product<"+args+">(scratch,q,group,panels,output)"
        check(wrapper.count(name)==1, name)
        wrapper = wrapper.replace(name, name[:-1].replace("byte_product","slice_product")+
            ",extent,host,last,plan,links,dw,acc,ref,bad,heads,batches)")
    text = bcs.render()

    def replace(old, new):
        nonlocal text
        check(text.count(old)==1, old)
        text = text.replace(old, new)

    scope = "namespace row_prefill_trial {"
    replace(scope, "namespace strata::sycl_backend::qwen4_row::prefill {\n"+
            product+wrapper+"}\n"+scope)
    replace("    int planes=0;", "    int planes=0, slice=0, batches=0;\n    long long padded=0, heads=0;")
    before = "        if(mode==3 || planes==8)"
    replace(before, """
        const char* value=std::getenv("STRATA_ROW_PP_SLICE");
        if(!value || *value<'0' || *value>'2' || value[1] || mode!=5 ||
           (planes!=7 && planes!=8)) throw std::runtime_error("PP slice setting");
        slice=*value-'0';
"""+before)
    replace("    s.offset+=rows;", "    s.padded+=g.padded[count];\n    s.offset+=rows;")
    start = text.index("        if(s.planes!=0) run.template")
    end = text.index("    if(s.upload_mode==2 && s.offset==s.hits", start)
    control = text[start:end]
    check(control.count("pp::accumulate<4>")==1, "group accumulation")
    replace(control, """        if(s.slice) {
            pp::slice_bytes<2,2,1>(512*s.slice,tok,s.last.data(),s.plan.data()+first,s.links,dw,acc,
                s.reference,bad,s.heads,s.batches,q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                s.scratch,pp::byte_scratch_words);
            flags();
        } else run.template operator()<2,2,1>();
    }
    if(!s.slice) {
        auto plan=s.plan.data()+first;
        pp::link_rows(rows,tok,s.last.data(),plan);
        ++s.batches;
        if(s.reference) for(int r=0;r<rows;++r) s.heads+=plan[r].token>=0;
        q.memcpy(s.links,plan,rows*sizeof(pp::Link));
        pp::accumulate<4>(q,rows,s.links,dw,y,acc);
    }
""")
    replace("    int bad=0;", r'''    std::fprintf(stderr,"ROWSLICE %d %d %lld %lld %d\n",s.slice,s.planes,s.padded,s.heads,s.batches);
    int bad=0;''')
    return text


def inputs():
    bcs.inputs()
    path = Path(__file__).resolve()
    check(git(ROOT, "show", sys.argv[1]+":"+str(path.relative_to(ROOT)))==path.read_bytes(), path)
    check(git(ROOT, "show", sys.argv[1]+":"+str(HEADER.relative_to(ROOT)))==HEADER.read_bytes(), HEADER)
    old = bcs.bridge.service.BCS_REV
    check(git(ROOT, "show", old+":bench/sycl/row_pp/bcs_build.py")
          ==Path(bcs.__file__).read_bytes(), "original BCS recipe")


if __name__=="__main__":
    bcs.bridge.inputs = inputs
    bcs.bridge.render = render
    with bcs.bridge.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        bcs.bridge.build()
