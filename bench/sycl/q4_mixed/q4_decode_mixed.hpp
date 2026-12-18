#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/math.hpp>
#include <cstdint>
#include <stdexcept>
namespace strata::kernels::q4_decode {
using Byte=uint8_t;
constexpr int rows=512,n=2048,q4=1152,q6=1680,q8=2176;
struct Route { int expert,first,width; };
template<int K> struct Quantized {
    int8_t x[K];
    float scale[K/32];
    int16_t sum[K/16];
};
using Activation=Quantized<n>;
using Hidden=Quantized<rows>;
static float fp16(const Byte* p) {
    uint16_t bits;
    __builtin_memcpy(&bits,p,2);
    return float(sycl::bit_cast<sycl::half>(bits));
}
static unsigned word(const void* p) {
    unsigned x;
    __builtin_memcpy(&x,p,4);
    return x;
}
static int dot4(unsigned x,unsigned y) {
    int t=0;
    #pragma unroll
    for(int j=0;j<4;++j) t+=int8_t(x>>(8*j))*int8_t(y>>(8*j));
    return t;
}
// A lane handles one group of 16 weights per K block. Explicit reduction
// order is shared with the host. Code extraction is checked separately.
static sycl::uint4 plane(const Byte* p,bool odd) {
    sycl::uint4 raw;
    const Byte* base=(const Byte*)__builtin_assume_aligned(p-(odd?2:0),4);
    __builtin_memcpy(&raw,base,16);
    if(!odd) return raw;
    return (raw>>16)|(sycl::uint4(raw[1],raw[2],raw[3],word(base+16))<<16);
}
// Negative exponent only. Reduce to +/-ln(2)/2 and reconstruct
// with an exact binary power. The tail below exp(-87) is negligible
// at the absolute error floor used by this component.
static float gated(float g,float u) {
    float x=-sycl::fabs(g);
    x=sycl::fmax(x,-87.f);
    int k=int(sycl::rint(x*1.4426950408889634f));
    float r=sycl::fma(float(k),-0.693145751953125f,x);
    r=sycl::fma(float(k),-1.4286068203094172e-6f,r);
    float p=1.f/40320;
    p=sycl::fma(p,r,1.f/5040);
    p=sycl::fma(p,r,1.f/720);
    p=sycl::fma(p,r,1.f/120);
    p=sycl::fma(p,r,1.f/24);
    p=sycl::fma(p,r,1.f/6);
    p=sycl::fma(p,r,.5f);
    p=sycl::fma(p,r,1.f);
    p=sycl::fma(p,r,1.f);
    float e=p*sycl::bit_cast<float>(unsigned(k+127)<<23);
    float top=g>=0?g:g*e;
#ifdef __SYCL_DEVICE_ONLY__
    float v=sycl::ext::intel::math::fdiv_rn(top,1.f+e);
#else
    float v=top/(1.f+e);
#endif
    return v*u;
}
static void finish(sycl::queue& q,const float* y,float* z,int cap,const int* start,const int* groups) {
    q.parallel_for(sycl::range<1>(cap*rows),[=](sycl::id<1> id) {
        int i=id[0],a=i/rows*(2*rows)+i%rows;
        if(start && (!*groups || i/rows<start[0] || i/rows>=start[*groups])) return;
        z[i]=gated(y[a],y[a+rows]);
    });
}

template<bool Fuse=false,int K>
static void prepare_gpu(sycl::queue& q,const float* src,Quantized<K>* out,int batch,const int* start=nullptr,const int* groups=nullptr) {
    q.parallel_for(sycl::nd_range<1>(batch*K/2,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int l=sg.get_local_linear_id(),i=it.get_global_linear_id()/16;
        int id=i/(K/32),g=i%(K/32);
        if(start && (!*groups || id<start[0]||id>=start[*groups])) return;
        float a,b;
        if constexpr(Fuse) {
            static_assert(K==rows);
            int offset=id*(2*rows)+g*32+l;
            a=gated(src[offset],src[offset+rows]);
            b=gated(src[offset+16],src[offset+rows+16]);
        } else {
            a=src[i*32+l];
            b=src[i*32+l+16];
        }
        float mx=sycl::reduce_over_group(sg,sycl::fmax(sycl::fabs(a),sycl::fabs(b)),sycl::maximum<float>());
        float mul=mx==0?0.f:sycl::ext::intel::math::fdiv_rn(127.f,mx);
        int lo=int(sycl::rint(a*mul)),hi=int(sycl::rint(b*mul));
        out[id].x[g*32+l]=lo;
        out[id].x[g*32+l+16]=hi;
        int s=sycl::reduce_over_group(sg,lo,sycl::plus<int>());
        int t=sycl::reduce_over_group(sg,hi,sycl::plus<int>());
        if(!l) {
            out[id].scale[g]=float(sycl::half(sycl::ext::intel::math::fdiv_rn(mx,127.f)));
            out[id].sum[g*2]=s;
            out[id].sum[g*2+1]=t;
        }
    });
}
// Each half-subgroup owns a row. Retain the original even and odd
// 16-value partials until the last reduction step.
template<int F,int K,int T>
static void pair_row(const Byte* w,const Quantized<K>* x,Route rt,sycl::sub_group sg,
                     float* out,int pos,const int* tok,const int* dst) {
    int g=sg.get_local_linear_id()%8;
    float even[T]={},odd[T]={};
    for(int k=0;k<K/256;++k,w+=F/8) {
        sycl::uint4 lo,hi;
        float d,m=0;
        int sc=1,mn=0;
        if constexpr(F==q4) {
            auto p=w+16+32*(g/2);
            lo=(plane(p,false)>>(4*(g%2)))&0x0f0f0f0fu;
            hi=(plane(p+16,false)>>(4*(g%2)))&0x0f0f0f0fu;
            sc=g<4?w[4+g]&63:(w[g]>>6)*16+(w[8+g]&15);
            mn=g<4?w[8+g]&63:(w[4+g]>>6)*16+(w[8+g]>>4);
            d=fp16(w); m=fp16(w+2);
        } else if constexpr(F==q6) {
            auto codes=[&](int pos) {
                auto low=plane(w+64*(g/4)+32*(g%2)+pos,F==q6 && k%2);
                auto high=plane(w+128+32*(g/4)+pos,F==q6 && k%2);
                return ((low>>(4*((g/2)%2)))&0x0f0f0f0fu) |
                       (((high>>(2*(g%4)))&0x03030303u)<<4);
            };
            lo=codes(0); hi=codes(16);
            d=fp16(w+208);
            auto scales=w+192;
            sc=int8_t(scales[2*g]); mn=int8_t(scales[2*g+1]);
        } else {
            static_assert(F==q8);
            lo=plane(w+34*g+2,g%2==0);
            hi=plane(w+34*g+18,g%2==0);
            d=fp16(w+34*g);
        }
        #pragma unroll
        for(int t=0;t<T;++t) {
            const auto& a=x[K==n?tok[rt.first+t]:rt.first+t];
            auto bytes=a.x+k*256+32*g;
            int u=0,v=0;
            #pragma unroll
            for(int j=0;j<4;++j) {
                u+=dot4(lo[j],word(bytes+4*j));
                v+=dot4(hi[j],word(bytes+16+4*j));
            }
            float e=d*(sc*u),o=d*(sc*v);
            if constexpr(F==q6) {
                e=d*(sc*(u-32*a.sum[16*k+2*g]));
                o=d*(mn*(v-32*a.sum[16*k+2*g+1]));
            }
            if constexpr(F==q4) {
                e-=m*(mn*a.sum[16*k+2*g]);
                o-=m*(mn*a.sum[16*k+2*g+1]);
            }
            even[t]=sycl::fma(e,a.scale[8*k+g],even[t]);
            odd[t]=sycl::fma(o,a.scale[8*k+g],odd[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<T;++t) {
        for(int step=4;step;step/=2) {
            even[t]+=sycl::permute_group_by_xor(sg,even[t],step);
            odd[t]+=sycl::permute_group_by_xor(sg,odd[t],step);
        }
        if(!g) out[(K==n?rt.first+t:dst[rt.first+t])*(K==n?2*rows:n)+pos]=even[t]+odd[t];
    }
}
template<int F,int K>
static void pair_tile(const Byte* w,const Quantized<K>* x,Route rt,sycl::sub_group sg,
                      float* out,int pos,const int* tok,const int* dst) {
    if(rt.width==8) pair_row<F,K,8>(w,x,rt,sg,out,pos,tok,dst);
    else if(rt.width==4) pair_row<F,K,4>(w,x,rt,sg,out,pos,tok,dst);
    else if(rt.width==2) pair_row<F,K,2>(w,x,rt,sg,out,pos,tok,dst);
    else pair_row<F,K,1>(w,x,rt,sg,out,pos,tok,dst);
}

// Matches the device table passed to native_expert_grouped. Staging
// offsets are absolute in the same token and destination arrays.
struct DecodeGroups {
    const unsigned long long* ptr;
    const int* start;
    const int* groups;
    const int* dst;
    const int* tok;
};

template<int D,int G,int U,int K>
static void paired(sycl::queue& q,DecodeGroups plan,int grid,const Quantized<K>* x,float* y) {
    constexpr int width=K==n?2*rows:n;
    constexpr int limit=(K==n||D==q4)?4:8;
    q.parallel_for(sycl::nd_range<1>(grid*width*8,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        int i=it.get_global_linear_id()/8,pos=i%width;
        auto sg=it.get_sub_group();
        for(int group=i/width;group<*plan.groups;group+=grid) {
            auto base=reinterpret_cast<const Byte*>(plan.ptr[group]);
            int end=plan.start[group+1];
            for(int first=plan.start[group];first<end;) {
                int left=end-first;
                int take=limit==8&&left>=8?8:left>=4?4:left>=2?2:1;
                Route rt{group,first,take};
                if constexpr(K==n) {
                    if(pos<rows) pair_tile<G>(base+pos*G,x,rt,sg,y,pos,plan.tok,plan.dst);
                    else pair_tile<U>(base+rows*G+(pos-rows)*U,x,rt,sg,y,pos,plan.tok,plan.dst);
                } else pair_tile<D>(base+rows*(G+U)+pos*(D/4),x,rt,sg,y,pos,plan.tok,plan.dst);
                first+=take;
            }
        }
    });
}

// Both calls use one in-order queue. The first owns activation packing,
// even if the resident group count is zero. The second reuses that tail.
static void mixed_grouped(sycl::queue& q,int down,DecodeGroups plan,int batch,
                          int staged_grid,const float* src,Byte* scratch,float* dst) {
    if(batch<1 || batch>8 || (down!=12 && down!=14))
        throw std::invalid_argument("unsupported Q4 mixed decode geometry");
    constexpr int top=8;
    const int cap=batch*top;
    // Existing scratch is 3 float planes and one Q8_1 plane per job.
    static_assert(sizeof(Activation)<=top*(rows/32)*36 && sizeof(Hidden)<=rows*sizeof(float));
    auto gu=reinterpret_cast<float*>(scratch);
    auto z=gu+2*cap*rows;
    auto x=reinterpret_cast<Activation*>(z+cap*rows);
    int grid=staged_grid?staged_grid:(cap<16?cap:16);
    if(!staged_grid) prepare_gpu(q,src,x,batch);
    paired<q4,q4,q8>(q,plan,grid,x,gu);
    if(down==14) {
        auto h=reinterpret_cast<Hidden*>(z);
        prepare_gpu<true>(q,gu,h,cap,plan.start,plan.groups);
        paired<q6,q4,q8>(q,plan,grid,h,dst);
    } else {
        finish(q,gu,z,cap,plan.start,plan.groups);
        // GU is dead after finish. Preserve both z and x while packing h.
        auto h=reinterpret_cast<Hidden*>(gu);
        prepare_gpu(q,z,h,cap,plan.start,plan.groups);
        paired<q4,q4,q8>(q,plan,grid,h,dst);
    }
}
} // namespace strata::kernels::q4_decode
