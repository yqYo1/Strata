#pragma once
#include <cmath>
#include "qwen4_row_layout.hpp"
#include "qwen4_row_handoff.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace strata::sycl_backend::qwen4_row::decode {
namespace esimd = sycl::ext::intel::esimd;
using Precision = esimd::xmx::dpas_argument_type;

// Device plan supplied by the scheduler. start indexes the shared tok/dst
// arrays across both launches. Each destination belongs to exactly one task.
struct Plan {
    const unsigned long long* ptr;
    const int *start,*count,*dst,*tok;
};
template<int k> struct alignas(32) Packed {
    int32_t a[k/4], sums[k/32];
    float step;
    int invalid;
};
struct Hidden {
    float gate[512],up[512];
    Packed<512> mid;
};
struct Scratch {
    Packed<2048>* x;
    Hidden* hit;
};
static_assert(sizeof(Packed<2048>)+8*sizeof(Hidden)<=8*6720);

template<bool down,bool parallel=false,bool report=false>
inline void prepare(sycl::queue& q, int batch, const float* input, const float* sign,
                    Scratch mem, Plan plan, unsigned* status=nullptr, int visit=-1) {
    constexpr int k=down?512:2048;
    const float norm=float(1./std::sqrt(double(k)));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float> row(k,h);
        h.parallel_for(sycl::nd_range<1>(batch*(down?8:1)*256,256),[=](sycl::nd_item<1> it) {
            int j=it.get_group_linear_id(), l=it.get_local_linear_id();
            Packed<k>* job;
            if constexpr(down) {
                int count=*plan.count;
                if constexpr(report) {
                    // One counter writer per submission, including empty
                    // resident batches. Staged jobs reuse the resident x.
                    if (!j && !l) {
                        if (count) ++status[1];
                        if (visit>=0) ++status[2+visit];
                    }
                    if (!l && visit>=0 && j<batch && mem.x[j].invalid)
                        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(status[0]).store(1);
                }
                if(!count || j<plan.start[0] || j>=plan.start[count]) return;
                job=&mem.hit[j].mid;
            } else job=mem.x+j;
            bool invalid=false;
            for(int i=l;i<k;i+=256) {
                float x;
                if constexpr(down) {
                    float g=mem.hit[j].gate[i], u=mem.hit[j].up[i];
                    if(!sycl::isfinite(g)) { invalid=true; g=0; }
                    x=row_swiglu(g,u);
                } else x=input[j*k+i];
                if(!sycl::isfinite(x)) { invalid=true; x=0; }
                row[i]=x*sign[i];
            }
            for(int span=1;span<k;span*=2) {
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
                job->step=delta*0x1p-12f;
                job->invalid=int(invalid);
                if constexpr(report && down) {
                    if (invalid)
                        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(status[0]).store(1);
                }
            }
            if constexpr(parallel) {
                // Assign one four-byte word per lane. Each eight-lane
                // group reduces the integer correction for a K32 block.
                auto sg=it.get_sub_group();
                int index=sg.get_group_linear_id()*sg.get_local_linear_range()+sg.get_local_linear_id();
                for(int w=index;w<k/4;w+=256) {
                    uint32_t word=0;
                    int sum=0;
#pragma unroll
                    for(int b=0;b<4;++b) {
                        float v=row[4*w+b]*norm;
                        int a=delta?sycl::clamp(int(sycl::rint(v/delta)),-127,127):0;
                        word|=(uint32_t(a)&255)<<(8*b);
                        sum+=a;
                    }
                    job->a[w]=sycl::bit_cast<int32_t>(word);
#pragma unroll
                    for(int span=1;span<8;span*=2)
                        sum+=sycl::permute_group_by_xor(sg,sum,span);
                    if(!(w&7)) job->sums[w/8]=sum;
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
                    job->a[l*8+w]=sycl::bit_cast<int32_t>(word);
                }
                job->sums[l]=sum;
            }
        });
    });
}

template<bool down,bool six,int rows>
SYCL_ESIMD_FUNCTION inline void tile(int first,int strip,int role,const uint8_t* base,
                                     Plan plan,Scratch mem,float* out) {
    constexpr int k=down?512:2048, groups=k/32;
    using Row=esimd::simd<int32_t,16>;
    using Tile=esimd::simd<int32_t,16*rows>;
    const Packed<k>* src[rows];
#pragma unroll
    for(int m=0;m<rows;++m) {
        if constexpr(down) src[m]=&mem.hit[first+m].mid;
        else src[m]=mem.x+plan.tok[first+m];
    }
    auto low=reinterpret_cast<const uint32_t*>(base);
    auto high=reinterpret_cast<const uint32_t*>(base+Layout::weights/2);
    auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
    auto units=reinterpret_cast<const uint16_t*>(tags+Layout::tag_bytes);
    Tile acc=0;
    for(int t=0;t<groups;++t) {
        int w=strip*groups+t;
        esimd::simd<int32_t,8*rows> a;
        esimd::simd<int32_t,rows> sums;
#pragma unroll
        for(int m=0;m<rows;++m) {
            a.template select<8,1>(8*m)=esimd::block_load<int32_t,8>(src[m]->a+8*t);
            sums[m]=src[m]->sums[t];
        }
        auto tag=esimd::convert<int32_t>(esimd::block_load<uint8_t,16>(tags+16*w));
        Row gain=tag>>3, b=((tag&7)^4)-4;
        Row correction=six?Row(1-4*b):Row(-15-b);
        auto lo=esimd::block_load<uint32_t,64>(low+64*w);
        Tile dot=esimd::xmx::dpas<8,rows,int32_t,int32_t,uint32_t,int32_t,
                                  Precision::u4,Precision::s8>(Tile(0),lo,a);
        if constexpr(six) {
            auto hi=esimd::block_load<uint32_t,32>(high+32*w);
            dot+=16*esimd::xmx::dpas<8,rows,int32_t,int32_t,uint32_t,int32_t,
                                      Precision::s2,Precision::s8>(Tile(0),hi,a);
        }
#pragma unroll
        for(int m=0;m<rows;++m) {
            Row v=dot.template select<16,1>(16*m);
            acc.template select<16,1>(16*m)+=(2*v+correction*int32_t(sums[m]))*gain;
        }
    }
    auto unit=esimd::block_load<uint16_t,16>(units+strip*16);
    auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
#pragma unroll
    for(int m=0;m<rows;++m) {
        Row v=acc.template select<16,1>(16*m);
        esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*src[m]->step;
        auto& hit=mem.hit[first+m];
        auto dst=down?out+plan.dst[first+m]*2048:(role?hit.up:hit.gate);
        esimd::block_store<float,16>(dst+strip*16,y);
    }
}

SYCL_ESIMD_FUNCTION inline esimd::simd<int8_t,256> decode_lut(esimd::simd<uint8_t,256> code) {
    // The 8 magnitudes 1,3,5,7,9,12,16,22 differ from 2*m
    // by 1,1,1,1,1,2,4,8. Store signed values for s8 DPAS.
    esimd::simd<int16_t,256> u=esimd::convert<int16_t>(code)-8;
    esimd::simd<int16_t,256> sign=u>>7, mag=u^sign;
    esimd::simd<int16_t,256> power=esimd::max<int>(mag-4,0);
    esimd::simd<int16_t,256> delta=esimd::simd<int16_t,256>(1)<<power;
    esimd::simd<int16_t,256> value=((mag+mag+delta)^sign)-sign;
    return esimd::convert<int8_t>(value);
}

template<int M>
SYCL_ESIMD_FUNCTION inline void compact_tile(int first,int strip,int role,const uint8_t* base,
                                             Plan plan,Scratch mem) {
    constexpr int k=2048,blocks=k/32,payload=Layout::weights/2;
    using Tile=esimd::simd<int32_t,16*M>;
    const Packed<k>* src[M];
#pragma unroll
    for(int m=0;m<M;m++) src[m]=mem.x+plan.tok[first+m];
    auto low=reinterpret_cast<const uint32_t*>(base);
    Tile acc=0;
    for(int t=0;t<blocks;t++) {
        auto word=esimd::block_load<uint32_t,64>(low+64*(strip*blocks+t));
        auto bytes=word.template bit_cast_view<uint8_t>().read();
        esimd::simd<int8_t,512> weights;
        weights.template select<256,1>(0)=decode_lut(bytes&15);
        weights.template select<256,1>(256)=decode_lut(bytes>>4);
        esimd::simd<int8_t,32*M> a;
#pragma unroll
        for(int m=0;m<M;m++) {
            auto x=esimd::block_load<int32_t,8>(src[m]->a+8*t);
            auto b=x.template bit_cast_view<int8_t>();
            a.template select<16,1>(32*m)=b.template select<16,2>(0);
            a.template select<16,1>(32*m+16)=b.template select<16,2>(1);
        }
        acc=esimd::xmx::dpas<8,M,int32_t,int32_t,uint32_t,int32_t,
                    Precision::s8,Precision::s8>(acc,weights.template bit_cast_view<uint32_t>().read(),
                                                 a.template bit_cast_view<int32_t>().read());
    }
    auto unit=esimd::block_load<uint16_t,16>(reinterpret_cast<const uint16_t*>(base+payload)+strip*16);
    auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
#pragma unroll
    for(int m=0;m<M;m++) {
        esimd::simd<int32_t,16> v=acc.template select<16,1>(16*m);
        esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*src[m]->step;
        auto& h=mem.hit[first+m];
        esimd::block_store<float,16>((role?h.up:h.gate)+strip*16,y);
    }
}

template<bool down,bool six,int rows,size_t gate_span>
SYCL_ESIMD_FUNCTION inline void decode_tile(int first,int strip,int role,const uint8_t* base,
                                            Plan plan,Scratch mem,float* out) {
    if constexpr(!down && gate_span!=Layout::gate_bytes)
        compact_tile<rows>(first,strip,role,base,plan,mem);
    else
        tile<down,six,rows>(first,strip,role,base,plan,mem,out);
}

template<bool down,bool six,bool wide,bool narrow=false,size_t gate_span=Layout::gate_bytes>
inline void project_device(sycl::queue& q,int batch,Plan plan,Scratch mem,float* out) {
    static_assert(gate_span==Layout::gate_bytes || gate_span==MixedLayout::compact_gate_bytes);
    constexpr int strips=down?128:32, work=down?strips:2*strips;
    q.parallel_for(sycl::nd_range<1>(batch*8*work,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), e=id/work, strip=id%strips;
        if(e>=*plan.count) return;
        int role=down?2:(id%work)/strips;
        auto base=reinterpret_cast<const uint8_t*>(plan.ptr[e])+role*gate_span;
        int i=plan.start[e], end=plan.start[e+1];
        if constexpr(wide && !narrow) {
            if(end-i==8) {
                decode_tile<down,six,8,gate_span>(i,strip,role,base,plan,mem,out);
                return;
            }
        }
        if constexpr(!narrow) {
            for(;i+4<=end;i+=4)
                decode_tile<down,six,4,gate_span>(i,strip,role,base,plan,mem,out);
        }
        // In short windows only a pair and a singleton are expected.
        // Still cover every entry if the plan repeats a token.
        while(i+2<=end) {
            decode_tile<down,six,2,gate_span>(i,strip,role,base,plan,mem,out);
            i+=2;
            if constexpr(!narrow) break;
        }
        if(i<end) decode_tile<down,six,1,gate_span>(i,strip,role,base,plan,mem,out);
    });
}

// Trusted device plan: 0..8*batch entries, monotone offsets, valid token,
// destination and record addresses. Always issue resident first (even if
// empty). Keep scratch live and inspect x and active mid invalid flags.
template<bool wide=false,bool parallel=false,bool report=false,bool parallel_down=parallel,
         bool compact=false>
inline void grouped(sycl::queue& q,int layer,int batch,Plan plan,bool staged,
                    const float* signs,const float* input,Scratch mem,float* output,unsigned* status=nullptr,int short_mask=0) {
    if(!q.is_in_order() || layer<0 || layer>=40 || batch<1 || batch>8 ||
       !plan.ptr || !plan.count || !plan.start || !plan.dst || !plan.tok ||
       !signs || !input || !mem.x || !mem.hit || !output)
        throw std::invalid_argument("row-v1 device arguments");
    if constexpr(report) if(!status) throw std::invalid_argument("row status");
    if constexpr(compact)
        if(!MixedLayout::compact(layer)) throw std::invalid_argument("compact decode layer");
    constexpr size_t span=compact?MixedLayout::compact_gate_bytes:Layout::gate_bytes;
    auto sign=signs+layer*(2048+512);
    if(!staged) prepare<false,parallel>(q,batch,input,sign,mem,plan);
    auto launch=[&]<bool down,bool six>() {
        if constexpr(report) {
            if((batch==2 || batch==3) && (short_mask & (down?2:1))) {
                project_device<down,six,wide,true,span>(q,batch,plan,mem,output);
                return;
            }
        }
        project_device<down,six,wide,false,span>(q,batch,plan,mem,output);
    };
    launch.template operator()<false,false>();
    prepare<true,parallel_down,report>(q,batch,input,sign+2048,mem,plan,status,staged?-1:layer);
    if constexpr(compact) launch.template operator()<true,true>();
    else if(layer<5) launch.template operator()<true,false>();
    else launch.template operator()<true,true>();
}

// The planner gives each token a byte of CPU ownership in router order.
// Both producers write absolute slot rows. Submit after CPU publication
// and the shared expert join. Keep mapped rows live through completion.
template<int lanes>
inline void combine(sycl::queue& q, int batch, const uint8_t* cpu_mask,
                    const float* mapped, const float* parts, const float* weights,
                    const float* shared, float* output) {
    if(!q.is_in_order() || batch<1 || batch>8 || !cpu_mask || !mapped ||
       !parts || !weights || !shared || !output)
        throw std::invalid_argument("row-v1 combine arguments");
    constexpr int n=Layout::hidden;
    static_assert(lanes==1 || lanes==4);
    q.parallel_for(sycl::range<1>(batch*n/lanes),[=](sycl::id<1> idx) {
        int i=idx[0]*lanes, t=i/n, col=i%n;
        unsigned mask=cpu_mask[t];
        auto row=[&](int k) {
            const float* src=(mask & (1u<<k)) ? mapped : parts;
            return src+(8*t+k)*n+col;
        };
        if constexpr(lanes==1) {
            float sum=*row(0)*weights[8*t];
#pragma unroll
            for(int k=1;k<8;++k) sum=sycl::fma(*row(k),weights[8*t+k],sum);
            output[i]=sum+shared[i];
        } else {
            auto load=[](const float* p) {
                sycl::float4 v;
                v.load(0,sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(p));
                return v;
            };
            auto sum=load(row(0))*weights[8*t];
#pragma unroll
            for(int k=1;k<8;++k)
                sum=sycl::fma(load(row(k)),sycl::float4(weights[8*t+k]),sum);
            (sum+load(shared+i)).store(0,
                sycl::address_space_cast<sycl::access::address_space::global_space,
                                         sycl::access::decorated::no>(output+i));
        }
    });
}
}  // namespace strata::sycl_backend::qwen4_row::decode
