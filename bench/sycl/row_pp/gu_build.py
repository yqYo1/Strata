"""Compare Gate/Up accumulation, paired products and inline SwiGLU."""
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
    product = src[start:split]
    pack = src[src.index("template<bool down,int width,int levels,bool cache=false>"):
               src.index("static_assert(sizeof(Token)")]
    pack = pack.replace("void pack(", "void packed_activation(")
    a = pack.index("                    float g=panel")
    b = pack.index("                } else x=",a)
    pack = pack[:a]+"                    x=panel->gate[m*k+i];\n"+pack[b:]
    product = product.replace("int format=0>", "int format,int mode>").replace(
        "void byte_product(", "void gu_product(").replace("tasks=down?strips:2*strips",
        "tasks=mode%3!=1?strips:2*strips")
    product = product.replace("constexpr int reuse=4;", "constexpr int reuse=mode<=3?2:4;")
    needle = "group.padded[group.count]/(8*reuse)*tasks,8),"
    check(product.count(needle)==1,"GU geometry")
    product = product.replace(needle,needle+"""
                   sycl::ext::oneapi::experimental::properties{
                       sycl::ext::intel::experimental::grf_size<(mode<=3?128:256)>},""")
    a = product.index("        Tile acc[reuse]")
    b = product.index("    });\n}",a)
    product = product[:a]+"""
        static_assert(!down && !six && format==2 && mode>=1 && mode<=6);
        Tile gate[reuse],up[reuse],gh[reuse],uh[reuse];
#pragma unroll
        for(int b=0;b<reuse;++b) gate[b]=up[b]=gh[b]=uh[b]=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto lo=esimd::block_load<uint32_t,128>(low+128*w);
            auto hi=esimd::block_load<uint32_t,64>(high+64*w);
            esimd::simd<uint32_t,128> ulo;
            esimd::simd<uint32_t,64> uhi;
            if constexpr(mode%3!=1) {
                ulo=esimd::block_load<uint32_t,128>(low+2*words+128*w);
                uhi=esimd::block_load<uint32_t,64>(high+2*words+64*w);
            }
#pragma unroll
            for(int b=0;b<reuse;++b) {
                auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                gate[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::u8,Precision::s8>(gate[b],lo,a);
                gh[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::s4,Precision::s8>(gh[b],hi,a);
                if constexpr(mode%3!=1) {
                    up[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::u8,Precision::s8>(up[b],ulo,a);
                    uh[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::s4,Precision::s8>(uh[b],uhi,a);
                }
            }
        }
#pragma unroll
        for(int b=0;b<reuse;++b) {
            gate[b]+=256*gh[b];
            if constexpr(mode%3!=1) up[b]+=256*uh[b];
        }
        auto unit=esimd::block_load<uint16_t,16>(units+strip*16);
        auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
        using F=esimd::simd<float,16>;
        F uscale;
        if constexpr(mode%3!=1) {
            auto u=esimd::block_load<uint16_t,16>(units+Layout::gate_bytes/2+strip*16);
            uscale=esimd::convert<float>(u.template bit_cast_view<sycl::half>().read());
        }
#pragma unroll
        for(int b=0;b<reuse;++b) {
            auto steps=esimd::block_load<float,8>(p[b].step);
#pragma unroll
            for(int m=0;m<8;++m) {
                Row v=gate[b].template select<16,1>(16*m);
                F y=(esimd::convert<float>(v)*scale)*float(steps[m]);
                int pos=m*512+strip*16;
                if constexpr(mode%3!=1) {
                    Row uv=up[b].template select<16,1>(16*m);
                    F u=(esimd::convert<float>(uv)*uscale)*float(steps[m]);
                    if constexpr(mode%3==2) esimd::block_store<float,16>(p[b].up+pos,u);
                    else y=gu_activation(y,u);
                }
                esimd::block_store<float,16>((role?p[b].up:p[b].gate)+pos,y);
            }
        }
"""+product[b:]
    activation = """
using GuFloat=esimd::simd<float,16>;
template<int variant=0>
SYCL_ESIMD_FUNCTION inline GuFloat gu_activation(GuFloat g,GuFloat u) {
    using F=GuFloat;
    using I=esimd::simd<int32_t,16>;
    auto bad=(g.template bit_cast_view<uint32_t>().read()&0x7fffffffU)>=0x7f800000U;
    F x=-g;
    x.merge(g*.5f,g<=-80.f);
    x.merge(0.f,(g>=80.f)|(g<=-110.f)|bad);
    F bias=.5f;
    bias.merge(-.5f,x<0.f);
    I n=esimd::convert<int32_t>(esimd::min(x*1.4426950408889634f,F(128.f))+bias);
    F nf=esimd::convert<float>(n);
    F r=(x-nf*0.693145751953125f)-esimd::min(nf*1.4286068203094172e-6f,F(1.f));
    F p=1.f/40320;
    p=esimd::min(p*r,F(1.f))+1.f/5040;
    p=esimd::min(p*r,F(1.f))+1.f/720;
    p=esimd::min(p*r,F(1.f))+1.f/120;
    p=esimd::min(p*r,F(1.f))+1.f/24;
    p=esimd::min(p*r,F(1.f))+1.f/6;
    p=esimd::min(p*r,F(1.f))+0.5f;
    p=esimd::min(p*r,F(1.f))+1.f;
    p=esimd::min(p*r,F(1.f))+1.f;
    I bits=(n+127)<<23;
    F ex=bits.template bit_cast_view<float>().read()*p;
    if constexpr(variant==2) return ex;
    F y;
    if constexpr(variant==0) y=esimd::div_ieee(g,F(1.f+ex));
    else y=g/(1.f+ex);
    y.merge(g,g>=80.f);
    y.merge((g*ex)*ex,g<=-80.f);
    y.merge(-0.f,g<=-110.f);
    y.merge(std::numeric_limits<float>::quiet_NaN(),bad);
    return y*u;
}
"""
    wrapper = src[split:src.index("// Build disjoint forward chains", split)]
    wrapper = wrapper.replace("int gate=0,int down=0,int wide=0", "int mode").replace(
        "void grouped_bytes(", "void gu_bytes(bool audit,int* bad,").replace(
        "byte_product<false,false,gate>", "gu_product<false,false,2,mode>").replace(
        "true,false,down>", "true,false,2>").replace("true,true,wide>", "true,true,1>")
    line = next(x for x in wrapper.splitlines() if "pack<true" in x)
    wrapper = wrapper.replace(line, "    if constexpr(mode%3==0) "+line.strip().replace(
        "pack<","packed_activation<")+"\n    else "+line.strip())
    wrapper = wrapper.replace("    if constexpr(mode%3==0) packed", """
    if constexpr(mode%3==0) if(audit) {
        q.parallel_for(sycl::range<1>(group.padded[group.count]*512),[=](sycl::id<1> id) {
            int j=id[0]/512, e=group.owner(j);
            int r=group.offset[e]+j-group.padded[e];
            if(r>=group.offset[e+1]) return;
            auto got=panels[j/8].gate[id[0]%4096];
            auto want=output[512*r+id[0]%512];
            if(sycl::bit_cast<uint32_t>(got)!=sycl::bit_cast<uint32_t>(want)) {
                sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space> latch(bad[1]);
                if(!latch.exchange(1)) {
                    int pos=512*r+id[0]%512;
                    bad[2]=layer;
                    bad[3]=pos;
                    bad[4]=sycl::bit_cast<int>(got);
                    bad[5]=sycl::bit_cast<int>(want);
                    bad[6]=sycl::bit_cast<int>(output[512*group.offset[group.count]+pos]);
                    bad[7]=sycl::bit_cast<int>(output[1024*group.offset[group.count]+pos]);
                }
            }
        });
    }
    if constexpr(mode%3==0) packed""")
    check("x=row_swiglu" not in pack and "int j=id/tasks" in product and
          "gu_product<false,false,2,mode>" in wrapper, "GU source")
    product = activation+pack+product
    text = bcs.render()

    def replace(old, new):
        nonlocal text
        check(text.count(old)==1, old)
        text = text.replace(old, new)

    scope = "namespace row_prefill_trial {"
    replace(scope, "#include <sycl/ext/intel/experimental/grf_size_properties.hpp>\nnamespace strata::sycl_backend::qwen4_row::prefill {\n"+
            product+wrapper+"}\n"+scope)
    replace("    int planes=0;", "    int planes=0, gu=0;\n    long long padded=0;")
    before = "        if(mode==3 || planes==8)"
    replace(before, """
        const char* value=std::getenv("STRATA_ROW_PP_GU");
        if(!value || *value<'0' || *value>'6' || value[1] || mode!=5 ||
           (planes!=7 && planes!=8)) throw std::runtime_error("PP gu setting");
        gu=*value-'0';
"""+before)
    replace("    s.offset+=rows;", "    s.padded+=g.padded[count];\n    s.offset+=rows;")
    marker = "    auto flags=[&] {"
    replace(marker, """
    if((s.gu==3 || s.gu==6) && s.reference && !s.layer && !first) {
        pp::Group sample;
        sample.add(g.weight[0],12);
        q.parallel_for(sycl::range<1>(384),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            int row=id[0]/32;
            pp::GuFloat gate=float(row), up=1.f;
            if(row==0) gate=std::numeric_limits<float>::infinity();
            if(row==1) gate=-std::numeric_limits<float>::infinity();
            if(row==2) gate=std::numeric_limits<float>::quiet_NaN();
            if(row==3) up=std::numeric_limits<float>::infinity();
            if(row==5) gate=-110.f;
            if(row==6) gate=-80.f;
            if(row==7) gate=80.f;
            if(row==8) { gate=-110.f; up=std::numeric_limits<float>::infinity(); }
            if(row==9) up=std::numeric_limits<float>::quiet_NaN();
            if(row==10) { gate=-std::numeric_limits<float>::infinity(); up=0.f; }
            if(row==11) { gate=-110.f; up=-std::numeric_limits<float>::infinity(); }
            pp::esimd::block_store<float,16>(panels[row/8].gate+(id[0]%256)*16,pp::gu_activation(gate,up));
        });
        q.parallel_for(sycl::range<1>(32),[=](sycl::id<1> i) {
            panels[i[0]/8].invalid[i[0]%8]=i[0]==4;
        });
        pp::packed_activation<true,32,4>(q,sample,nullptr,dt,s.device_signs+2048,panels);
        q.parallel_for(sycl::range<1>(32),[=](sycl::id<1> i) {
            int j=i[0];
            bool invalid=j<5 || (j>=8 && j<=11);
            auto& panel=panels[j/8];
            bool mismatch=panel.invalid[j%8]!=int(invalid) || (invalid && j!=4 && panel.step[j%8]!=0);
            if(j==4) mismatch|=!(panel.step[4]>0);
            if(j>=5 && j<=7) {
                float gate=j==5?-110.f:(j==6?-80.f:80.f);
                mismatch|=sycl::bit_cast<uint32_t>(panel.gate[(j%8)*512])!=
                          sycl::bit_cast<uint32_t>(row_swiglu(gate,1.f));
            }
            if(mismatch)
                sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(*bad).store(1);
        });
    }
"""+marker)
    call = "pp::grouped_bytes<gate,down,wide>(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,"
    replace(call, """if constexpr(gate==2) {
            auto paired=[&]<int mode>() {
                pp::gu_bytes<mode>(s.reference!=nullptr,bad,q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                                   s.scratch,pp::byte_scratch_words);
            };
            if((s.gu==3 || s.gu==6) && s.reference) {
                if(!s.layer && !first) {
                    // After the format-0 group, gate and up still contain its
                    // two separate FP32 projections. Compare the same 8 rows.
                    q.parallel_for(sycl::range<1>(256),[=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                        int i=id[0]*16;
                        auto g=pp::esimd::block_load<float,16>(panels->gate+i);
                        auto u=pp::esimd::block_load<float,16>(panels->up+i);
                        pp::esimd::block_store<float,16>(y+i,pp::gu_activation<0>(g,u));
                        pp::esimd::block_store<float,16>(y+i+4096,pp::gu_activation<1>(g,u));
                        pp::esimd::block_store<float,16>(y+i+8192,pp::gu_activation<2>(g,u));
                    });
                    q.parallel_for(sycl::range<1>(4096),[=](sycl::id<1> id) {
                        int i=id[0];
                        float g=panels->gate[i],u=panels->up[i];
                        y[i+12288]=row_swiglu(g,u);
                        y[i+16384]=sycl::fabs(g)<80?row_exp_reduced(-g):0.f;
                        y[i+20480]=g;
                        y[i+24576]=u;
                    });
                    std::vector<float> values(7*4096);
                    q.memcpy(values.data(),y,values.size()*4).wait_and_throw();
                    int seen=0,ieee=0,plain=0,exp=0;
                    for(int i=0;i<4096;++i) {
                        auto v=[&](int n){return values[4096*n+i];};
                        auto bits=[&](int n){return std::bit_cast<uint32_t>(v(n));};
                        if(std::fabs(v(5))>=80 || i/512>=g.offset[1]) continue;
                        ++seen;
                        if(bits(0)!=bits(3) || bits(1)!=bits(3) || bits(2)!=bits(4)) {
                            if(!ieee && !plain && !exp)
                                std::fprintf(stderr,"GUFIRST %08x %08x %08x %08x %08x %08x %08x\\n",
                                             bits(5),bits(6),bits(0),bits(1),bits(3),bits(2),bits(4));
                        }
                        ieee+=bits(0)!=bits(3);
                        plain+=bits(1)!=bits(3);
                        exp+=bits(2)!=bits(4);
                    }
                    std::fprintf(stderr,"GUDIAG %d %d %d %d\\n",seen,ieee,plain,exp);
                }
                q.parallel_for(sycl::range<1>(g.padded[count]*512),[=](sycl::id<1> i) {
                    int j=i[0]/512, e=g.owner(j),r=g.offset[e]+j-g.padded[e];
                    auto& panel=panels[j/8];
                    if(r<g.offset[e+1]) {
                        int pos=512*r+i[0]%512;
                        float a=panel.gate[i[0]%4096], b=panel.up[i[0]%4096];
                        y[pos]=row_swiglu(a,b);
                        y[pos+512*rows]=a;
                        y[pos+1024*rows]=b;
                    }
                    panel.up[i[0]%4096]=std::numeric_limits<float>::quiet_NaN();
                });
            }
            if(s.gu==6) paired.template operator()<6>();
            else if(s.gu==5) paired.template operator()<5>();
            else if(s.gu==4) paired.template operator()<4>();
            else if(s.gu==3) paired.template operator()<3>();
            else if(s.gu==2) paired.template operator()<2>();
            else if(s.gu==1) paired.template operator()<1>();
            else pp::grouped_bytes<2,2,1>(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                                         s.scratch,pp::byte_scratch_words);
        } else """+call)
    replace("    int bad=0;", r'''    std::fprintf(stderr,"ROWGU %d %d %lld\n",s.gu,s.planes,s.padded);
    int bad=0;''')
    replace("bad=allocate<int>(1);","bad=allocate<int>(8);")
    replace("q.memset(bad,0,4);","q.memset(bad,0,32);")
    check(text.count("(*bad).store(1)")==3,"flag count")
    for bit in ("(1<<(3+j%24))","2","4"):
        text=text.replace("(*bad).store(1)","(*bad).fetch_or("+bit+")",1)
    read="    s.q.memcpy(&bad,s.bad,4).wait_and_throw();"
    replace(read,read+"""
    if(s.reference && (s.gu==3 || s.gu==6)) {
        int d[8];
        s.q.memcpy(d,s.bad,32).wait_and_throw();
        std::fprintf(stderr,"GUFLAGS %x %d %d %d %08x %08x %08x %08x\\n",
                     d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7]);
        bad|=d[1];
    }""")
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
