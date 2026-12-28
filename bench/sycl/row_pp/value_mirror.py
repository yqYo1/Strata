"""Independent device, direct mapped and normal D2H observables for serial PP."""

from hashlib import sha256
import value_build
from dual_unit import check

HELPERS = r"""// The diagnostic owns no model memory. All its commands are in the PP
// queue, including stores into mapped host memory independent of D2H.
namespace serial_pp_check {
inline uint32_t bits(const float* p) {
    uint32_t u;
    std::memcpy(&u, p, sizeof(u));
    return u;
}
struct Mirror {
    sycl::queue& q;
    const size_t n;
    uint32_t* dev = nullptr;
    float* map = nullptr;
    uint8_t* diff = nullptr;
    void reserve() {
        if (dev) return;
        dev=sycl::malloc_device<uint32_t>(n,q);
        map=sycl::malloc_host<float>(4*n,q);
        diff=sycl::malloc_host<uint8_t>(3*n,q);
        if (!dev || !map || !diff) throw std::bad_alloc();
        std::memset(map,255,4*n*sizeof(float));
        std::memset(diff,255,3*n);
    }
    void snapshot(const float* p, size_t slot) {
        auto* const baseline=dev;
        float* const copy=map+n*slot;
        uint8_t* const flags=slot?diff+n*(slot-1):nullptr;
        q.parallel_for(sycl::range<1>(n),[=](sycl::id<1> i) {
            const float x=p[i[0]];
            const uint32_t u=sycl::bit_cast<uint32_t>(x);
            copy[i[0]]=x;
            if (flags) flags[i[0]]=uint8_t(u!=baseline[i[0]]);
            else baseline[i[0]]=u;
        }).wait_and_throw();
    }
    ~Mirror() {
        if (!dev && !map && !diff) return;
        q.wait();
        if (dev) sycl::free(dev,q);
        if (map) sycl::free(map,q);
        if (diff) sycl::free(diff,q);
    }
};
inline bool compare(int call,const char* path,const float* a,const float* b,
                    size_t n,const uint8_t* expected=nullptr) {
    size_t bad=0,first=n,last=n,runs=0,invalid=0,flag_errors=0;
    bool changed=false;
    for(size_t i=0;i<n;++i) {
        const bool different=bits(a+i)!=bits(b+i);
        if(expected && expected[i]!=uint8_t(different)) ++flag_errors;
        const bool finite=std::isfinite(a[i]) && std::isfinite(b[i]);
        if(!finite) ++invalid;
        bool now=different || !finite;
        if(now) {
            if(!bad) first=i;
            last=i;
            ++bad;
            if(!changed) ++runs;
        }
        changed=now;
    }
    if(bad || flag_errors)
        std::fprintf(stderr,"ROWVDIFF %d %s %zu %zu %zu %zu %zu %zu %08x %08x\n",
            call,path,bad,first,last,runs,invalid,flag_errors,
            bad?bits(a+first):0u,bad?bits(b+first):0u);
    return !bad && !flag_errors;
}
} // namespace serial_pp_check
"""

BEFORE = r"""                static thread_local int visit = 0;
                const int call=++visit;
                const char* probe=std::getenv("STRATA_ROW_VALUE_MIRROR");
                if(!probe || (*probe!='0' && *probe!='1') || probe[1] || size<524289)
                    throw std::runtime_error("invalid PP mirror request");
                const bool full=*probe=='1';
                serial_pp_check::Mirror m{*st,size};
                if(full) {
                    m.reserve();
                    st->memset(b.attn,255,bytes);
                }
"""

AFTER = r"""                using serial_pp_check::bits;
                const float *const x=control.data(), *const y=candidate.data();
                if (full) m.snapshot(b.attn,1);
                std::fprintf(stderr,"ROWVEDGE %d %d %08x %08x %08x %08x %08x %08x\n",
                    call,int(full),bits(x),bits(y),bits(x+524287),bits(y+524287),
                    bits(x+524288),bits(y+524288));
                if(full || count) {
                    // In the minimally instrumented run the first device
                    // output no longer exists. Save B first if it failed.
                    if(!full) {
                        m.reserve();
                        m.snapshot(b.attn,0);
                    }
                    st->memset(b.attn,255,bytes);
                    launch<2,2,true,5>(*st,b,nb);
                    m.snapshot(b.attn,2);
                    st->memset(b.attn,255,bytes);
                    launch<2,2,true,1>(*st,b,nb);
                    m.snapshot(b.attn,3);
                    bool ok = !count;
                    using serial_pp_check::compare;
                    if(count) ok &= compare(call,"D2H_AB",x,y,size);
                    if(full) {
                        ok &= compare(call,"A0_D2H",m.map,x,size);
                        ok &= compare(call,"B0_D2H",m.map+size,y,size);
                        ok &= compare(call,"A0_B0",m.map,m.map+size,size,m.diff);
                    } else {
                        ok &= compare(call,"B0_D2H",m.map,y,size);
                        ok &= compare(call,"A1_D2H",m.map+3*size,x,size);
                    }
                    ok &= compare(call,full?"A0_B1":"B0_B1",m.map,m.map+2*size,size,m.diff+size);
                    ok &= compare(call,full?"A0_A1":"B0_A1",m.map,m.map+3*size,size,m.diff+2*size);
                    ok &= compare(call,"B1_A1",m.map+2*size,m.map+3*size,size);
                    if(full) ok &= compare(call,"B0_B1",m.map+size,m.map+2*size,size);
                    std::fprintf(stderr,"ROWVMAP %d %d %08x %08x %08x %08x\n",call,int(ok),bits(m.map),
                        full?bits(m.map+size):0u,bits(m.map+2*size),bits(m.map+3*size));
                    if (!ok && !count) throw std::runtime_error("mapped PP value mismatch");
                }
"""


def render():
    src = value_build.render()
    check(
        sha256(src.encode()).hexdigest()
        == "d6a77018c3aa9f9d37b619f95760c72b84f2a86b07abb5d248c4abc73a75dbe6",
        "stopped PP source",
    )

    def add(anchor, code, after=False):
        nonlocal src
        check(src.count(anchor) == 1, anchor)
        new = anchor + code if after else code + anchor
        src = src.replace(anchor, new)

    add("#include <vector>", "#include <new>\n")
    add("bool qsa_prompt_attn_esimd(const float* q,", HELPERS + "\n")
    add("                launch<2, 2, true, 1>(*st,b,nb);", BEFORE)
    add(
        "st->memcpy(control.data(),b.attn,bytes).wait_and_throw();\n",
        "                if (full) m.snapshot(b.attn,0);\n",
        True,
    )
    add('                if(count) {\n                    std::fprintf(stderr,"ROWVALUE_DIFF', AFTER)
    return src
