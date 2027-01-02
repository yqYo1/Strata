// B570 serial decode. Keep the FWHT direction and all rounding points.
#pragma once
#include "../../../include/strata/sycl/qwen4_row_device.hpp"

namespace row_tg::transform {
namespace dev = strata::sycl_backend::qwen4_row::decode;
using Input = dev::Packed<2048>;

// Three consecutive Sylvester stages with the small stride first.
inline void octet(float (&x)[8]) {
#pragma unroll
    for(int bit=1;bit<8;bit*=2) {
#pragma unroll
        for(int p=0;p<4;++p) {
            int i=p+(p/bit)*bit;
            float a=x[i],b=x[i+bit];
            x[i]=a+b;
            x[i+bit]=a-b;
        }
    }
}

template<bool parallel>
inline void prepare(sycl::queue& q,int width,const float* src,const float* sign,Input* target) {
    constexpr int K=2048;
    const float norm=float(1./std::sqrt(double(K)));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float> tile(K,h);
        h.parallel_for(sycl::nd_range<1>(width*256,256),[=](sycl::nd_item<1> it)
                       [[sycl::reqd_sub_group_size(32)]] {
            const auto sg=it.get_sub_group();
            const int lane=sg.get_local_linear_id(), sub=sg.get_group_linear_id();
            const int tid=sub*32+lane, token=it.get_group_linear_id();
            auto& result=target[token];
            bool invalid=false;
            float x[8];
#pragma unroll
            for(int i=0;i<8;++i) {
                int j=sub*256+i*32+lane;
                float v=src[token*K+j];
                if(!sycl::isfinite(v)) { invalid=true; v=0; }
                x[i]=v*sign[j];
            }
            // Each subgroup owns 256 consecutive elements. Lanes cover
            // the first five stages and registers the next three.
#pragma unroll
            for(int d=1;d<32;d*=2) {
#pragma unroll
                for(int i=0;i<8;++i) {
                    float v=x[i],u=sycl::permute_group_by_xor(sg,v,d);
                    x[i]=(lane&d) ? u-v : v+u;
                }
            }
            octet(x);
#pragma unroll
            for(int i=0;i<8;++i) tile[sub*256+i*32+lane]=x[i];
            it.barrier(sycl::access::fence_space::local_space);
            // A lane now handles one index from all eight subgroups.
#pragma unroll
            for(int i=0;i<8;++i) x[i]=tile[256*i+tid];
            it.barrier(sycl::access::fence_space::local_space);
            octet(x);
            float peak=0;
#pragma unroll
            for(int i=0;i<8;++i) {
                float v=x[i]*norm;
                invalid|=!sycl::isfinite(v);
                peak=sycl::fmax(peak,sycl::fabs(v));
                tile[256*i+tid]=v;
            }
            it.barrier(sycl::access::fence_space::local_space);
            invalid=sycl::any_of_group(it.get_group(),invalid);
            peak=sycl::reduce_over_group(it.get_group(),peak,sycl::maximum<float>());
            float delta=(!invalid && peak)?sycl::fmax(peak/127.f,1.e-30f):0.f;
            if(!tid) {
                result.step=delta*0x1p-12f;
                result.invalid=int(invalid);
            }
            auto word=[&](int w,int& sum) {
                uint32_t bits=0;
#pragma unroll
                for(int b=0;b<4;++b) {
                    int a=delta?sycl::clamp(int(sycl::rint(tile[w*4+b]/delta)),-127,127):0;
                    bits|=(uint32_t(a)&255)<<(8*b);
                    sum+=a;
                }
                result.a[w]=sycl::bit_cast<int32_t>(bits);
            };
            if constexpr(parallel) {
                for(int w=tid;w<K/4;w+=256) {
                    int sum=0;
                    word(w,sum);
#pragma unroll
                    for(int span=1;span<8;span*=2) sum+=sycl::permute_group_by_xor(sg,sum,span);
                    if(!(w&7)) result.sums[w/8]=sum;
                }
            } else if(tid<K/32) {
                int sum=0;
                for(int w=0;w<8;++w) word(8*tid+w,sum);
                result.sums[tid]=sum;
            }
        });
    });
}
} // namespace row_tg::transform
