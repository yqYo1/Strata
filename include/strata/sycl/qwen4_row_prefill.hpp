#pragma once
#include <cmath>
#include "qwen4_row_layout.hpp"
#include "qwen4_row_handoff.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace strata::sycl_backend::qwen4_row::prefill {
namespace esimd = sycl::ext::intel::esimd;
using Precision = esimd::xmx::dpas_argument_type;

// Layer-major groups are known at submission time. Pad only within each
// slice so that neither a butterfly nor a DPAS tile straddles two experts.
struct Group {
    const uint8_t* weight[16]{};
    int offset[17]{}, padded[17]{};
    int count=0;

    void add(const uint8_t* record,int rows) {
        if(!record || count>=16 || rows<=0 || rows>8192-offset[count])
            throw std::invalid_argument("row prefill group");
        weight[count]=record;
        offset[count+1]=offset[count]+rows;
        padded[count+1]=padded[count]+((rows+31)&~31);
        ++count;
    }
    int owner(int row) const {
        int e=0;
        while(e+1<count && row>=padded[e+1]) ++e;
        return e;
    }
};

// A8 is tiled [8 rows][32 columns] and reused for the narrower down input.
// The caller checks invalid for every live row after the queue finishes.
struct alignas(64) Panel {
    int32_t a[8*2048/4], sum[8*2048/32];
    float step[8], gate[8*512], up[8*512];
    int invalid[8];
};

// Compact token-major input shared across the eight expert choices.
// Pad the tail so every row starts on a cache-line boundary.
struct alignas(64) Token {
    int32_t a[512],sum[64];
    float step;
    int invalid;
};

template<bool down,int width,int levels,bool cache=false>
inline void pack(sycl::queue& q,Group group,const uint16_t* input,const int* tok,
                 const float* sign,Panel* panels,Token* bank=nullptr,int tokens=0) {
    static_assert(!cache || (!down && width!=0));
    static_assert((width==0 && levels==0) || (width==16 && levels==4) ||
                  (width==32 && (levels==4 || levels==5)));
    constexpr int k=down?512:2048;
    const float norm=float(1./std::sqrt(double(k)));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float> row(k,h);
        auto range=sycl::nd_range<1>(size_t(cache?tokens:group.padded[group.count])*256,256);
        auto body=[=](sycl::nd_item<1> it) {
            int j=it.get_group_linear_id(), l=it.get_local_linear_id();
            auto sg=it.get_sub_group();
            int lane=sg.get_local_linear_id();
            if constexpr(width) l=width*sg.get_group_linear_id()+lane;
            int r=j;
            bool live=true;
            if constexpr(!cache) {
                int e=group.owner(j);
                r=j-group.padded[e]+group.offset[e];
                live=r<group.offset[e+1];
            }
            Panel* panel=nullptr;
            if constexpr(!cache) panel=panels+j/8;
            int m=j%8;
            bool invalid=false;
            for(int i=l;i<k;i+=256) {
                float x=0;
                if(!live) { row[i]=0; continue; }
                if constexpr(down) {
                    float g=panel->gate[m*k+i], u=panel->up[m*k+i];
                    if(!sycl::isfinite(g)) { invalid=true; g=0; }
                    x=row_swiglu(g,u);
                } else x=float(sycl::bit_cast<sycl::half>(input[size_t(cache?j:tok[r])*k+i]));
                if(!sycl::isfinite(x)) { invalid=true; x=0; }
                x*=sign[i];
                if constexpr(width) {
#pragma unroll
                    for(int span=1;span<(1<<levels);span*=2) {
                        float peer=sycl::permute_group_by_xor(sg,x,span);
                        x=(lane&span)?peer-x:x+peer;
                    }
                }
                row[i]=x;
            }
            for(int span=1<<levels;span<k;span*=2) {
                sycl::group_barrier(it.get_group());
                for(int p=l;p<k/2;p+=256) {
                    int i=p+(p/span)*span;
                    float u=row[i],v=row[i+span];
                    row[i]=u+v;
                    row[i+span]=u-v;
                }
            }
            sycl::group_barrier(it.get_group());
            float peak=0;
            for(int i=l;i<k;i+=256) {
                float v=row[i]*norm;
                invalid|=!sycl::isfinite(v);
                peak=sycl::fmax(peak,sycl::fabs(v));
            }
            invalid=sycl::any_of_group(it.get_group(),invalid);
            peak=sycl::reduce_over_group(it.get_group(),peak,sycl::maximum<float>());
            float delta=(!invalid && peak)?sycl::fmax(peak/127.f,1.e-30f):0.f;
            if(!l) {
                if constexpr(cache) {
                    bank[j].step=delta*0x1p-12f;
                    bank[j].invalid=int(invalid);
                } else {
                    panel->step[m]=delta*0x1p-12f;
                    if constexpr(down) panel->invalid[m]|=int(invalid);
                    else panel->invalid[m]=int(invalid);
                }
            }
            if constexpr(width) {
                // Eight adjacent lanes contribute one word each per K32.
                for(int w=l;w<k/4;w+=256) {
                    uint32_t word=0;
                    int sum=0;
#pragma unroll
                    for(int b=0;b<4;++b) {
                        float v=row[4*w+b]*norm;
                        int a=delta?sycl::clamp(int(sycl::rint(v/delta)),-127,127):0;
                        word|=(uint32_t(a)&255)<<(8*b);
                        sum+=a;
                    }
                    if constexpr(cache) bank[j].a[w]=sycl::bit_cast<int32_t>(word);
                    else panel->a[(8*(w/8)+m)*8+w%8]=sycl::bit_cast<int32_t>(word);
#pragma unroll
                    for(int span=1;span<8;span*=2)
                        sum+=sycl::permute_group_by_xor(sg,sum,span);
                    if(!(lane&7)) {
                        if constexpr(cache) bank[j].sum[w/8]=sum;
                        else panel->sum[w/8*8+m]=sum;
                    }
                }
            } else if(l<k/32) {
                int sum=0;
                for(int w=0;w<8;++w) {
                    uint32_t word=0;
                    for(int b=0;b<4;++b) {
                        float v=row[32*l+4*w+b]*norm;
                        int a=delta?sycl::clamp(int(sycl::rint(v/delta)),-127,127):0;
                        word|=(uint32_t(a)&255)<<(8*b);
                        sum+=a;
                    }
                    panel->a[(8*l+m)*8+w]=sycl::bit_cast<int32_t>(word);
                }
                panel->sum[l*8+m]=sum;
            }
        };
        if constexpr(width==0) h.parallel_for(range,body);
        else h.parallel_for(range,[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(width)]] {
            body(it);
        });
    });
}

static_assert(sizeof(Token)==2368);
inline void prepare_bank(sycl::queue& q,int layer,int tokens,const uint16_t* input,
                         const float* signs,Token* bank) {
    if(!q.is_in_order() || layer<0 || layer>=40 || tokens<1 || tokens>1048576 ||
       !input || !signs || !bank) throw std::invalid_argument("row prefill bank");
    pack<false,32,4,true>(q,{},input,nullptr,signs+layer*2560,nullptr,bank,tokens);
}

template<int threads>
inline void gather(sycl::queue& q,Group group,const int* tok,const Token* bank,Panel* panels) {
    static_assert(threads==64 || threads==128 || threads==256);
    q.parallel_for(sycl::nd_range<1>(group.padded[group.count]*threads,threads),[=](sycl::nd_item<1> it) {
        int j=it.get_group_linear_id(),l=it.get_local_linear_id(),m=j%8;
        int e=group.owner(j),r=j-group.padded[e]+group.offset[e];
        bool live=r<group.offset[e+1];
        auto& src=bank[live?tok[r]:0];
        auto& dst=panels[j/8];
        if(!l) {
            dst.step[m]=live?src.step:0.f;
            dst.invalid[m]=live?src.invalid:0;
        }
        if(l<64) dst.sum[l*8+m]=live?src.sum[l]:0;
#pragma unroll
        for(int i=l;i<512;i+=threads)
            dst.a[(i/8*8+m)*8+i%8]=live?src.a[i]:0;
    });
}

template<bool down,bool six,int reuse,size_t gate_span=Layout::gate_bytes>
inline void product(sycl::queue& q,Group group,Panel* panels,float* output) {
    static_assert(down || gate_span==Layout::gate_bytes);
    static_assert(reuse==1 || reuse==2 || reuse==4);
    constexpr int strips=down?128:32, tasks=down?strips:2*strips;
    constexpr int groups=(down?512:2048)/32;
    using Row=esimd::simd<int32_t,16>;
    using Tile=esimd::simd<int32_t,128>;
    q.parallel_for(sycl::nd_range<1>(group.padded[group.count]/(8*reuse)*tasks,8),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), strip=id%strips, role=down?2:(id%tasks)/strips;
        int j=id/tasks*8*reuse, e=group.owner(j);
        int r=j-group.padded[e]+group.offset[e];
        if(r>=group.offset[e+1]) return;
        auto base=group.weight[e]+role*gate_span;
        auto p=panels+j/8;
        auto low=reinterpret_cast<const uint32_t*>(base);
        auto high=reinterpret_cast<const uint32_t*>(base+Layout::weights/2);
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        auto units=reinterpret_cast<const uint16_t*>(tags+Layout::tag_bytes);
        Tile acc[reuse];
#pragma unroll
        for(int b=0;b<reuse;++b) acc[b]=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto tag=esimd::convert<int32_t>(esimd::block_load<uint8_t,16>(tags+16*w));
            Row gain=tag>>3, bias=((tag&7)^4)-4;
            Row correction=six?Row(1-4*bias):Row(-15-bias);
            auto lo=esimd::block_load<uint32_t,64>(low+64*w);
            esimd::simd<uint32_t,32> hi;
            if constexpr(six) hi=esimd::block_load<uint32_t,32>(high+32*w);
#pragma unroll
            for(int b=0;b<reuse;++b) {
                auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                auto sums=esimd::block_load<int32_t,8>(p[b].sum+8*t);
                Tile dot=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::u4,Precision::s8>(Tile(0),lo,a);
                if constexpr(six)
                    dot+=16*esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::s2,Precision::s8>(Tile(0),hi,a);
#pragma unroll
                for(int m=0;m<8;++m) {
                    Row v=dot.template select<16,1>(16*m);
                    acc[b].template select<16,1>(16*m)+=(2*v+correction*int32_t(sums[m]))*gain;
                }
            }
        }
        auto unit=esimd::block_load<uint16_t,16>(units+strip*16);
        auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
#pragma unroll
        for(int b=0;b<reuse;++b) {
            auto steps=esimd::block_load<float,8>(p[b].step);
#pragma unroll
            for(int m=0;m<8;++m) {
                int row=r+b*8+m;
                if(!down || row<group.offset[e+1]) {
                    Row v=acc[b].template select<16,1>(16*m);
                    esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*float(steps[m]);
                    auto dst=down?output+row*2048:(role?p[b].up:p[b].gate)+m*512;
                    esimd::block_store<float,16>(dst+strip*16,y);
                }
            }
        }
    });
}

// Device token IDs index the layer's FP16 activation bank. Return dense
// FP32 rows to the existing ordered per-slice weighted scatter.
template<int gate_tiles,int down_tiles,int width=0,int levels=0,int threads=0>
inline void grouped(sycl::queue& q,int layer,Group group,const uint16_t* input,const int* tok,
                    const float* signs,Panel* panels,size_t capacity,float* output,const Token* bank=nullptr) {
    if(!q.is_in_order() || layer<0 || layer>=40 || group.count<1 || group.count>16 ||
       (!threads && !input) || !tok || !signs || !panels || !output || capacity<size_t(group.padded[group.count]/8))
        throw std::invalid_argument("row prefill arguments");
    auto sign=signs+layer*2560;
    if constexpr(threads) {
        static_assert(width==32 && levels==4);
        if(!bank) throw std::invalid_argument("missing token bank");
        gather<threads>(q,group,tok,bank,panels);
    } else pack<false,width,levels>(q,group,input,tok,sign,panels);
    product<false,false,gate_tiles>(q,group,panels,output);
    pack<true,width,levels>(q,group,input,tok,sign+2048,panels);
    if(layer<5) product<true,false,down_tiles>(q,group,panels,output);
    else product<true,true,down_tiles>(q,group,panels,output);
}
// In-order queue scratch is shared by the gate/up pair and down.
// Two VNNI byte planes preserve each signed coefficient exactly.
inline constexpr size_t byte_scratch_words=16*Layout::weights;
template<bool down,bool six,int format=0,size_t gate_span=Layout::gate_bytes>
inline void byte_product(uint32_t* scratch,sycl::queue& q,Group group,Panel* panels,float* output) {
    // One word per four consecutive K coefficients in each byte plane.
    // Slot indices are local to the group and consumed on the same queue.
    constexpr int words=Layout::weights/4, roles=down?1:2;
    static_assert(down || gate_span==Layout::gate_bytes);
    static_assert(format==0 || format==(six?1:2));
    if constexpr(format!=0) {
        // Consume one original u4 word per lane. Its two byte quads
        // occupy consecutive VNNI rows. For four-bit weights only,
        // gain <= 31 and -4 <= bias <= 3 imply -558 <= c <= 589.
        // Thus the signed upper byte fits in [-3,2] without rounding.
        q.parallel_for(sycl::range<1>(group.count*roles*words/2),[=](sycl::id<1> id) {
            int idx=id[0], slot=idx/(words/2), i=idx%(words/2);
            auto base=group.weight[slot/roles]+(down?2:slot%roles)*gate_span;
            int w=i/64, lane=i%16, pack=i/16%4;
            auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
            int tag=tags[16*w+lane], bias=((tag&7)^4)-4;
            uint32_t lo=reinterpret_cast<const uint32_t*>(base)[i], hi=0;
            if constexpr(six)
                hi=reinterpret_cast<const uint32_t*>(base+Layout::weights/2)
                    [32*w+16*(pack/2)+lane]>>(16*(pack%2));
            uint32_t upper=0;
            auto dst=scratch+2*slot*words;
#pragma unroll
            for(int half=0;half<2;++half) {
                uint32_t lower=0,full=0;
#pragma unroll
                for(int j=0;j<4;++j) {
                    int k=4*half+j;
                    int v=int((lo>>(4*k))&15);
                    if constexpr(six) v+=16*(int(((hi>>(2*k))&3)^2)-2);
                    uint32_t c=(tag>>3)*(2*v+(six?1-4*bias:-15-bias));
                    lower|=(c&255)<<(8*j);
                    if constexpr(format==2) upper|=((c>>8)&15)<<(4*k);
                    else full|=((c>>8)&255)<<(8*j);
                }
                int out=w*128+32*pack+16*half+lane;
                dst[out]=lower;
                if constexpr(format==1) dst[words+out]=full;
            }
            if constexpr(format==2) dst[words+i]=upper;
        });
    } else q.parallel_for(sycl::range<1>(group.count*roles*words),[=](sycl::id<1> id) {
        int idx=id[0], slot=idx/words, i=idx%words;
        int role=down?2:slot%roles;
        auto base=group.weight[slot/roles]+role*gate_span;
        auto low=reinterpret_cast<const uint32_t*>(base);
        auto high=reinterpret_cast<const uint32_t*>(base+Layout::weights/2);
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        int w=i/128, lane=i%16, pack=i/16%8;
        int tag=tags[16*w+lane], bias=((tag&7)^4)-4;
        uint32_t lo=low[64*w+16*(pack/2)+lane]>>(16*(pack%2));
        uint32_t hi=six?high[32*w+16*(pack/4)+lane]>>(8*(pack%4)):0;
        uint32_t l=0,u=0;
#pragma unroll
        for(int j=0;j<4;++j) {
            int v=int((lo>>(4*j))&15);
            if constexpr(six) v+=16*(int(((hi>>(2*j))&3)^2)-2);
            uint32_t c=(tag>>3)*(2*v+(six?1-4*bias:-15-bias));
            l|=(c&255)<<(8*j);
            u|=((c>>8)&255)<<(8*j);
        }
        scratch[2*slot*words+i]=l;
        scratch[(2*slot+1)*words+i]=u;
    });
    constexpr int reuse=4;
    constexpr int strips=down?128:32, tasks=down?strips:2*strips;
    constexpr int groups=(down?512:2048)/32;
    using Row=esimd::simd<int32_t,16>;
    using Tile=esimd::simd<int32_t,128>;
    q.parallel_for(sycl::nd_range<1>(group.padded[group.count]/(8*reuse)*tasks,8),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id();
        {
            // Transpose each complete 8 x tasks rectangle. The final
            // partial rectangle keeps the original one-to-one mapping.
            int base=id/(8*tasks)*(8*tasks);
            if(base+8*tasks<=group.padded[group.count]/(8*reuse)*tasks) {
                int local=id-base;
                id=base+(local%8)*tasks+local/8;
            }
        }
        int strip=id%strips, role=down?2:(id%tasks)/strips;
        int j=id/tasks*8*reuse, e=group.owner(j);
        int r=j-group.padded[e]+group.offset[e];
        if(r>=group.offset[e+1]) return;
        auto base=group.weight[e]+role*gate_span;
        auto p=panels+j/8;
        auto low=scratch+2*(roles*e+(down?0:role))*words;
        auto high=low+words;
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        auto units=reinterpret_cast<const uint16_t*>(tags+Layout::tag_bytes);
        Tile acc[reuse],upper[reuse];
#pragma unroll
        for(int b=0;b<reuse;++b) acc[b]=upper[b]=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto lo=esimd::block_load<uint32_t,128>(low+128*w);
            constexpr int high_words=format==2?64:128;
            auto hi=esimd::block_load<uint32_t,high_words>(high+high_words*w);
#pragma unroll
            for(int b=0;b<reuse;++b) {
                auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                acc[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::u8,Precision::s8>(acc[b],lo,a);
                upper[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    (format==2?Precision::s4:Precision::s8),Precision::s8>(upper[b],hi,a);
            }
        }
#pragma unroll
        for(int b=0;b<reuse;++b) acc[b]+=256*upper[b];
        auto unit=esimd::block_load<uint16_t,16>(units+strip*16);
        auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
#pragma unroll
        for(int b=0;b<reuse;++b) {
            auto steps=esimd::block_load<float,8>(p[b].step);
#pragma unroll
            for(int m=0;m<8;++m) {
                int row=r+b*8+m;
                if(!down || row<group.offset[e+1]) {
                    Row v=acc[b].template select<16,1>(16*m);
                    esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*float(steps[m]);
                    auto dst=down?output+row*2048:(role?p[b].up:p[b].gate)+m*512;
                    esimd::block_store<float,16>(dst+strip*16,y);
                }
            }
        }
    });
}

// The PP path reuses one signed byte plane for all tokens assigned to
// a record. Leave the original scratch slot pitch unchanged for Down.
inline void prefill_lut_product(sycl::queue& q,Group group,Panel* panels,uint32_t* tmp) {
    constexpr int gate=MixedLayout::compact_gate_bytes;
    constexpr int words=Layout::weights/8;
    q.parallel_for(sycl::range<1>(group.count*2*words),[=](sycl::id<1> ix) {
        int id=ix[0], slot=id/words, i=id%words, role=slot%2;
        auto base=group.weight[slot/2]+role*gate;
        uint32_t packed=reinterpret_cast<const uint32_t*>(base)[i];
        int w=i/64, lane=i%16, pack=i/16%4;
        auto dst=tmp+4*words*slot;
#pragma unroll
        for(int h=0;h<2;h++) {
            uint32_t lo=0;
#pragma unroll
            for(int j=0;j<4;j++) {
                int pos=h*4+j, c=(packed>>(4*pos))&15;
                int m=c<8?7-c:c-8;
                int mag=2*m+(1<<(m>4?m-4:0));
                uint32_t v=c<8?-mag:mag;
                lo|=(v&255)<<(8*j);
            }
            dst[128*w+32*pack+16*h+lane]=lo;
        }
    });
    using Tile=esimd::simd<int32_t,128>;
    int total=group.padded[group.count]/32*64;
    q.parallel_for(sycl::nd_range<1>(total,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), chunk=id/512*512;
        if(chunk+512<=total) id=chunk+id%8*64+id%512/8;
        int strip=id%32, role=id/32%2, j=id/64*32, e=group.owner(j);
        auto p=panels+j/8;
        auto base=group.weight[e]+role*gate;
        auto src=tmp+4*words*(2*e+role);
        Tile acc[4]={Tile(0),Tile(0),Tile(0),Tile(0)};
        for(int t=0;t<64;t++) {
            auto lo=esimd::block_load<uint32_t,128>(src+128*(strip*64+t));
#pragma unroll
            for(int b=0;b<4;b++) {
                auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                acc[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::s8,Precision::s8>(acc[b],lo,a);
            }
        }
        auto units=reinterpret_cast<const uint16_t*>(base+Layout::weights/2);
        auto u=esimd::block_load<uint16_t,16>(units+16*strip);
        auto scale=esimd::convert<float>(u.template bit_cast_view<sycl::half>().read());
#pragma unroll
        for(int b=0;b<4;b++) {
            auto step=esimd::block_load<float,8>(p[b].step);
#pragma unroll
            for(int m=0;m<8;m++) {
                esimd::simd<int32_t,16> v=acc[b].template select<16,1>(m*16);
                esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*float(step[m]);
                esimd::block_store<float,16>((role?p[b].up:p[b].gate)+512*m+16*strip,y);
            }
        }
    });
}

// Diagnostic only. Decode the nibbles in scalar K order, without using
// the byte-plane conversion, its addressing or an XMX product.
inline void prefill_lut_reference(sycl::queue& q,Group group,Panel* panels) {
    q.parallel_for(sycl::range<1>(group.padded[group.count]*1024),[=](sycl::id<1> ix) {
        int j=ix[0]/1024, role=ix[0]/512%2, r=ix[0]%512;
        const auto* base=group.weight[group.owner(j)]+role*MixedLayout::compact_gate_bytes;
        const auto* units=reinterpret_cast<const uint16_t*>(base+Layout::weights/2);
        auto& panel=panels[j/8];
        int m=j%8, sum=0;
        constexpr int levels[16]={-22,-16,-12,-9,-7,-5,-3,-1,1,3,5,7,9,12,16,22};
        for(int t=0;t<64;t++) {
            auto* src=base+256*(64*(r/16)+t)+4*(r%16);
            auto* a=reinterpret_cast<const uint8_t*>(panel.a+64*t+8*m);
            for(int h=0;h<4;h++)
                for(int b=0;b<4;b++) {
                    unsigned code=src[64*h+b];
                    sum+=levels[code&15]*sycl::bit_cast<int8_t>(a[8*h+2*b])
                        +levels[code>>4]*sycl::bit_cast<int8_t>(a[8*h+2*b+1]);
                }
        }
        float scale=float(sycl::bit_cast<sycl::half>(units[r]));
        (role?panel.up:panel.gate)[512*m+r]=(float(sum)*scale)*panel.step[m];
    });
}

template<bool reference=false,int wide=1>
inline void prefill_lut_grouped(sycl::queue& q,int layer,Group group,const int* tok,const float* signs,
                                Panel* panels,size_t capacity,float* output,const Token* bank,
                                uint32_t* scratch,size_t words) {
    if(!MixedLayout::compact(layer) || !q.is_in_order() || group.count<1 || group.count>16 ||
       !tok || !signs || !panels || !output || !bank || !scratch || words<byte_scratch_words ||
       capacity<size_t(group.padded[group.count]/8))
        throw std::invalid_argument("row LUT prefill arguments");
    gather<128>(q,group,tok,bank,panels);
    if constexpr(reference) prefill_lut_reference(q,group,panels);
    else prefill_lut_product(q,group,panels,scratch);
    pack<true,32,4>(q,group,nullptr,tok,signs+layer*2560+2048,panels);
    constexpr auto span=MixedLayout::compact_gate_bytes;
    if constexpr(reference) product<true,true,2,span>(q,group,panels,output);
    else byte_product<true,true,wide,span>(scratch,q,group,panels,output);
}

template<int gate=0,int down=0,int wide=0>
inline void grouped_bytes(sycl::queue& q,int layer,Group group,const int* tok,const float* signs,
                          Panel* panels,size_t capacity,float* output,const Token* bank,
                          uint32_t* scratch,size_t words) {
    if(!q.is_in_order() || layer<0 || layer>=40 || group.count<1 || group.count>16 ||
       !tok || !signs || !panels || !output || !bank || !scratch || words<byte_scratch_words ||
       capacity<size_t(group.padded[group.count]/8))
        throw std::invalid_argument("row prefill byte arguments");
    gather<128>(q,group,tok,bank,panels);
    byte_product<false,false,gate>(scratch,q,group,panels,output);
    pack<true,32,4>(q,group,nullptr,tok,signs+layer*2560+2048,panels);
    if(layer<5) byte_product<true,false,down>(scratch,q,group,panels,output);
    else byte_product<true,true,wide>(scratch,q,group,panels,output);
}

// Build disjoint forward chains in the exact order of the compact rows.
// last must be initialized to -1 once. Restore touched slots immediately
// so the per-group host work stays proportional to the number of hits.
struct Link { int token, next; };
inline void link_rows(int n,const int* tok,int* last,Link* links) {
    for(int i=0;i<n;++i) {
        int t=tok[i], prev=last[t];
        links[i]={prev<0?t:-1,-1};
        if(prev>=0) links[prev].next=i;
        last[t]=i;
    }
    for(int i=0;i<n;++i) last[tok[i]]=-1;
}

// One owner per token. No atomics or changes to FP32 FMA order. The
// in-order queue preserves dependencies between consecutive groups.
template<int lanes>
inline void accumulate(sycl::queue& q,int n,const Link* links,const float* w,
                       const float* rows,float* bank) {
    static_assert(lanes==4 || lanes==8);
    q.parallel_for(sycl::nd_range<1>(n*256,256),[=](sycl::nd_item<1> it) {
        int r=it.get_group_linear_id(), t=links[r].token;
        if(t<0) return;
        for(size_t d=it.get_local_linear_id()*lanes;d<2048;d+=256*lanes) {
            r=it.get_group_linear_id();
            auto dst=bank+size_t(t)*2048+d;
            sycl::vec<float,lanes> a;
            a.load(0,dst);
            do {
                sycl::vec<float,lanes> x;
                x.load(0,rows+size_t(r)*2048+d);
                a=sycl::fma(sycl::vec<float,lanes>(w[r]),x,a);
                r=links[r].next;
            } while(r>=0);
            a.store(0,dst);
        }
    });
}
}  // namespace strata::sycl_backend::qwen4_row::prefill
