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

template<bool down,int width,int levels>
inline void pack(sycl::queue& q,Group group,const uint16_t* input,const int* tok,
                 const float* sign,Panel* panels) {
    static_assert((width==0 && levels==0) || (width==16 && levels==4) ||
                  (width==32 && (levels==4 || levels==5)));
    constexpr int k=down?512:2048;
    const float norm=float(1./std::sqrt(double(k)));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float> row(k,h);
        auto range=sycl::nd_range<1>(group.padded[group.count]*256,256);
        auto body=[=](sycl::nd_item<1> it) {
            int j=it.get_group_linear_id(), l=it.get_local_linear_id();
            auto sg=it.get_sub_group();
            int lane=sg.get_local_linear_id();
            if constexpr(width) l=width*sg.get_group_linear_id()+lane;
            int e=group.owner(j), r=j-group.padded[e]+group.offset[e];
            bool live=r<group.offset[e+1];
            auto& p8=panels[j/8];
            int m=j%8;
            bool invalid=false;
            for(int i=l;i<k;i+=256) {
                float x=0;
                if(!live) { row[i]=0; continue; }
                if constexpr(down) {
                    float g=p8.gate[m*k+i], u=p8.up[m*k+i];
                    if(!(sycl::fabs(g)<80.f)) { invalid=true; g=0; }
                    x=row_swiglu(g,u);
                } else x=float(sycl::bit_cast<sycl::half>(input[size_t(tok[r])*k+i]));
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
                p8.step[m]=delta*0x1p-12f;
                if constexpr(down) p8.invalid[m]|=int(invalid);
                else p8.invalid[m]=int(invalid);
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
                    p8.a[(8*(w/8)+m)*8+w%8]=sycl::bit_cast<int32_t>(word);
#pragma unroll
                    for(int span=1;span<8;span*=2)
                        sum+=sycl::permute_group_by_xor(sg,sum,span);
                    if(!(lane&7)) p8.sum[w/8*8+m]=sum;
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
                    p8.a[(8*l+m)*8+w]=sycl::bit_cast<int32_t>(word);
                }
                p8.sum[l*8+m]=sum;
            }
        };
        if constexpr(width==0) h.parallel_for(range,body);
        else h.parallel_for(range,[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(width)]] {
            body(it);
        });
    });
}

template<bool down,bool six,int reuse>
inline void product(sycl::queue& q,Group group,Panel* panels,float* output) {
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
        auto base=group.weight[e]+role*Layout::gate_bytes;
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
template<int gate_tiles,int down_tiles,int width=0,int levels=0>
inline void grouped(sycl::queue& q,int layer,Group group,const uint16_t* input,const int* tok,
                    const float* signs,Panel* panels,size_t capacity,float* output) {
    if(!q.is_in_order() || layer<0 || layer>=40 || group.count<1 || group.count>16 ||
       !input || !tok || !signs || !panels || !output || capacity<size_t(group.padded[group.count]/8))
        throw std::invalid_argument("row prefill arguments");
    auto sign=signs+layer*2560;
    pack<false,width,levels>(q,group,input,tok,sign,panels);
    product<false,false,gate_tiles>(q,group,panels,output);
    pack<true,width,levels>(q,group,input,tok,sign+2048,panels);
    if(layer<5) product<true,false,down_tiles>(q,group,panels,output);
    else product<true,true,down_tiles>(q,group,panels,output);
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
