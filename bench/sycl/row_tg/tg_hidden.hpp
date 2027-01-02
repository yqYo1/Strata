// Serial row-v1 TG. The gate/up result of one routed token lives in one
// workgroup. Keep the original packing and increasing Sylvester stage order.
#pragma once
#include "qwen4_row_device.hpp"

namespace row_tg::hidden_trial {
namespace dev = strata::sycl_backend::qwen4_row::decode;
using strata::sycl_backend::qwen4_row::row_swiglu;

// Each group of four lanes initially holds one element in each of four
// different K32 blocks. Exchange one bit of the register and lane indices
// at a time so the four bytes of a packed word belong to one lane.
inline void transpose(sycl::sub_group sg,int lane,int (&v)[4]) {
#pragma unroll
    for(int d=1;d<=2;d*=2) {
#pragma unroll
        for(int k=0;k<4;++k) if(!(k&d)) {
            int send=(lane&d)?v[k]:v[k+d];
            int recv=sycl::permute_group_by_xor(sg,send,d);
            if(lane&d) v[k]=recv;
            else v[k+d]=recv;
        }
    }
}

template<int Group,bool Direct>
inline void prepare(sycl::queue& q,int batch,const float* sign,dev::Scratch mem,
                    dev::Plan plan,unsigned* status,int visit) {
    static_assert(Group==128 || Group==64 || (Group==32 && Direct));
    constexpr int K=512, N=K/Group, groups=Group/32;
    const float norm=float(1./std::sqrt(double(K)));
    q.submit([&](sycl::handler& h) {
        // Group=32 has no inter-subgroup traffic.
        sycl::local_accessor<float> tile(Group>32?K:1,h);
        h.parallel_for(sycl::nd_range<1>(batch*8*Group,Group),[=](sycl::nd_item<1> it)
                       [[sycl::reqd_sub_group_size(32)]] {
            auto sg=it.get_sub_group();
            int lane=sg.get_local_linear_id(),sub=sg.get_group_linear_id();
            int j=it.get_group_linear_id(),tid=sub*32+lane,count=*plan.count;
            auto fault=[&] {
                sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(status[0]).store(1);
            };
            if(!tid) {
                if(!j) {
                    if(count) ++status[1];
                    if(visit>=0) ++status[2+visit];
                }
                if(visit>=0 && j<batch && mem.x[j].invalid) fault();
            }
            if(!count || j<plan.start[0] || j>=plan.start[count]) return;
            auto& r=mem.hit[j];
            bool invalid=false;
            float x[N];
#pragma unroll
            for(int i=0;i<N;++i) {
                int k=(sub*N+i)*32+lane;
                float g=r.gate[k],u=r.up[k];
                if(!sycl::isfinite(g)) { invalid=true; g=0; }
                float v=row_swiglu(g,u);
                if(!sycl::isfinite(v)) { invalid=true; v=0; }
                x[i]=v*sign[k];
            }
#pragma unroll
            for(int d=1;d<32;d*=2) {
#pragma unroll
                for(int i=0;i<N;++i) {
                    float a=x[i],b=sycl::permute_group_by_xor(sg,a,d);
                    x[i]=(lane&d)?b-a:a+b;
                }
            }
#pragma unroll
            for(int bit=1;bit<N;bit*=2) {
#pragma unroll
                for(int i=0;i<N;++i) if(!(i&bit)) {
                    float a=x[i],b=x[i+bit];
                    x[i]=a+b; x[i+bit]=a-b;
                }
            }
            if constexpr(Group>32) {
#pragma unroll
                for(int i=0;i<N;++i) tile[(sub*N+i)*32+lane]=x[i];
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for(int i=0;i<N;++i) x[i]=tile[i*Group+tid];
                // Each register now steps by Group. The remaining
                // physical spans are N*32, 2*N*32, ... up to 256.
#pragma unroll
                for(int bit=N/groups;bit<N;bit*=2) {
#pragma unroll
                    for(int i=0;i<N;++i) if(!(i&bit)) {
                        float a=x[i],b=x[i+bit];
                        x[i]=a+b; x[i+bit]=a-b;
                    }
                }
            }
            if constexpr(!Direct) it.barrier(sycl::access::fence_space::local_space);
            float peak=0;
#pragma unroll
            for(int i=0;i<N;++i) {
                float v=x[i]*norm;
                invalid|=!sycl::isfinite(v);
                peak=sycl::fmax(peak,sycl::fabs(v));
                x[i]=v;
                if constexpr(!Direct) tile[i*Group+tid]=v;
            }
            if constexpr(!Direct) it.barrier(sycl::access::fence_space::local_space);
            invalid=sycl::any_of_group(it.get_group(),invalid);
            peak=sycl::reduce_over_group(it.get_group(),peak,sycl::maximum<float>());
            float delta=(!invalid && peak)?sycl::fmax(peak/127.f,1.e-30f):0.f;
            if(!tid) {
                r.mid.step=delta*0x1p-12f;
                r.mid.invalid=int(invalid);
                if(invalid) fault();
            }
#pragma unroll
            for(int p=0;p<N;p+=4) {
                int word=tid+(p/4)*Group;
                int v[4];
#pragma unroll
                for(int k=0;k<4;++k) {
                    float f;
                    if constexpr(Direct) f=x[p+k];
                    else f=tile[4*word+k];
                    v[k]=delta?sycl::clamp(int(sycl::rint(f/delta)),-127,127):0;
                }
                if constexpr(Direct) {
                    transpose(sg,lane,v);
                    word=8*((p+(lane&3))*groups+sub)+(lane>>2);
                }
                uint32_t bits=0;
                int sum=0;
#pragma unroll
                for(int k=0;k<4;++k) {
                    bits|=(uint32_t(v[k])&255)<<(8*k);
                    sum+=v[k];
                }
                r.mid.a[word]=sycl::bit_cast<int32_t>(bits);
#pragma unroll
                for(int d=1;d<8;d*=2) sum+=sycl::permute_group_by_xor(sg,sum,Direct?4*d:d);
                if(!(word&7)) r.mid.sums[word/8]=sum;
            }
        });
    });
}
} // namespace row_tg::hidden_trial
