#pragma once
#include "qwen4_row_layout.hpp"
#include "qwen4_row_handoff.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace strata::sycl_backend::qwen4_row::decode {
namespace esimd = sycl::ext::intel::esimd;
using Precision = esimd::xmx::dpas_argument_type;

// Each slot holds a batch of four contiguous rows for one expert.
// Reuse the wide activation storage for the down input on the same queue.
struct alignas(64) DeviceJob {
    int32_t a[4*2048/4], sums[4*2048/32];
    float step[4], gate[4*512], up[4*512];
    int invalid[4];
};

template<bool down>
inline void prepare(sycl::queue& q, int count, const float* input, const float* sign, DeviceJob* jobs) {
    constexpr int k=down?512:2048;
    const float norm=float(1./std::sqrt(double(k)));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float> row(k,h);
        h.parallel_for(sycl::nd_range<1>(count*4*256,256),[=](sycl::nd_item<1> it) {
            int j=it.get_group_linear_id(), l=it.get_local_linear_id(), m=j%4;
            auto& job=jobs[j/4];
            bool invalid=false;
            for(int i=l;i<k;i+=256) {
                float x;
                if constexpr(down) {
                    float g=job.gate[m*k+i], u=job.up[m*k+i];
                    if(!(sycl::fabs(g)<80.f)) { invalid=true; g=0; }
                    x=row_swiglu(g,u);
                } else x=input[j*k+i];
                if(!sycl::isfinite(x)) { invalid=true; x=0; }
                row[i]=x*sign[i];
            }
            for(int span=1;span<k;span*=2) {
                it.barrier(sycl::access::fence_space::local_space);
                for(int p=l;p<k/2;p+=256) {
                    int i=p+(p/span)*span;
                    float u=row[i],v=row[i+span];
                    row[i]=u+v;
                    row[i+span]=u-v;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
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
                job.step[m]=delta*0x1p-12f;
                if constexpr(down) job.invalid[m]|=int(invalid);
                else job.invalid[m]=int(invalid);
            }
            if(l<k/32) {
                int sum=0;
                for(int w=0;w<8;++w) {
                    uint32_t word=0;
                    for(int b=0;b<4;++b) {
                        float v=row[32*l+4*w+b]*norm;
                        int a=delta?sycl::clamp(int(sycl::rint(v/delta)),-127,127):0;
                        word|=(uint32_t(a)&255)<<(8*b);
                        sum+=a;
                    }
                    job.a[(4*l+m)*8+w]=sycl::bit_cast<int32_t>(word);
                }
                job.sums[4*l+m]=sum;
            }
        });
    });
}

template<bool down,bool six>
inline void project_device(sycl::queue& q, int count, const uint8_t* records, size_t stride,
                           DeviceJob* jobs, float* out) {
    constexpr int n=down?2048:512, groups=(down?512:2048)/32;
    constexpr int strips=n/16, work=down?strips:2*strips;
    using Row=esimd::simd<int32_t,16>;
    using Tile=esimd::simd<int32_t,64>;
    q.parallel_for(sycl::nd_range<1>(count*work,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), e=id/work, strip=id%strips;
        int role=down?2:(id%work)/strips;
        auto& job=jobs[e];
        auto base=records+e*stride+role*Layout::gate_bytes;
        auto low=reinterpret_cast<const uint32_t*>(base);
        auto high=reinterpret_cast<const uint32_t*>(base+Layout::weights/2);
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        auto units=reinterpret_cast<const uint16_t*>(tags+Layout::tag_bytes);
        Tile acc=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto a=esimd::block_load<int32_t,32>(job.a+32*t);
            auto sums=esimd::block_load<int32_t,4>(job.sums+4*t);
            auto tag=esimd::convert<int32_t>(esimd::block_load<uint8_t,16>(tags+16*w));
            Row gain=tag>>3, b=((tag&7)^4)-4;
            Row correction=six?Row(1-4*b):Row(-15-b);
            auto lo=esimd::block_load<uint32_t,64>(low+64*w);
            Tile dot=esimd::xmx::dpas<8,4,int32_t,int32_t,uint32_t,int32_t,
                                      Precision::u4,Precision::s8>(Tile(0),lo,a);
            if constexpr(six) {
                auto hi=esimd::block_load<uint32_t,32>(high+32*w);
                dot+=16*esimd::xmx::dpas<8,4,int32_t,int32_t,uint32_t,int32_t,
                                          Precision::s2,Precision::s8>(Tile(0),hi,a);
            }
#pragma unroll
            for(int m=0;m<4;++m) {
                Row v=dot.template select<16,1>(16*m);
                acc.template select<16,1>(16*m)+=(2*v+correction*int32_t(sums[m]))*gain;
            }
        }
        auto unit=esimd::block_load<uint16_t,16>(units+strip*16);
        auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
        auto steps=esimd::block_load<float,4>(job.step);
        auto dst=down?out+e*4*n:(role?job.up:job.gate);
#pragma unroll
        for(int m=0;m<4;++m) {
            Row v=acc.template select<16,1>(16*m);
            esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*float(steps[m]);
            esimd::block_store<float,16>(dst+m*n+strip*16,y);
        }
    });
}

// Caller keeps all buffers alive through completion and checks invalid[] before use.
inline void four_rows(sycl::queue& q, int layer, int count, const uint8_t* records,
                      const float* signs, const float* input, DeviceJob* jobs, float* output) {
    if(!q.is_in_order() || layer<0 || layer>=40 || count<1 || count>256 ||
       !records || !signs || !input || !jobs || !output)
        throw std::invalid_argument("row-v1 device arguments");
    auto sign=signs+layer*(2048+512);
    auto stride=Layout::stride(layer);
    prepare<false>(q,count,input,sign,jobs);
    project_device<false,false>(q,count,records,stride,jobs,output);
    prepare<true>(q,count,input,sign+2048,jobs);
    if(layer<5) project_device<true,false>(q,count,records,stride,jobs,output);
    else project_device<true,true>(q,count,records,stride,jobs,output);
}
}  // namespace strata::sycl_backend::qwen4_row::decode
