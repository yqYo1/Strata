#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

// Prefill-only Q4_K. Each subgroup writes one full 256-element
// FP16 block. Grouping only changes where the expert is fetched.
namespace bank_prefill {
constexpr int elements = 512*2048;
constexpr int blocks = elements/256;
constexpr int bytes = blocks*144;

inline void expand(sycl::queue& q, const uint8_t* base, uint16_t* gu, uint16_t* down, int count) {
    auto ygu = reinterpret_cast<sycl::half*>(gu);
    auto yd = reinterpret_cast<sycl::half*>(down);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(count*3*blocks*32),sycl::range<1>(128)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        int id=it.get_global_linear_id()/32;
        int lane=it.get_sub_group().get_local_linear_id();
        int expert=id/(3*blocks), part=id/blocks%3, b=id%blocks;
        auto p=base+id*144;
        auto meta=reinterpret_cast<const sycl::half*>(p);
        float d=meta[0], minimum=meta[1];
        auto target=part==2 ? yd+expert*elements+b*256 :
            ygu+expert*elements*2+((b/8*2+part)*8+b%8)*256;
        uint32_t word=reinterpret_cast<const uint32_t*>(p+16)[lane];
        int stripe=lane/8, col=lane%8*4;
#pragma unroll
        for(int hi=0;hi<2;++hi) {
            int g=2*stripe+hi, j=g%4;
            int s=g<4 ? p[j+4]&63 : ((p[j+12]&15)|((p[j+4]>>6)<<4));
            int m=g<4 ? p[j+8]&63 : ((p[j+12]>>4)|((p[j+8]>>6)<<4));
            float step=d*s, offset=minimum*m;
            sycl::vec<sycl::half,4> result;
#pragma unroll
            for(int c=0;c<4;++c)
                result[c]=sycl::half(step*((word>>(8*c+4*hi))&15)-offset);
            result.store(0,sycl::address_space_cast<sycl::access::address_space::global_space,
                sycl::access::decorated::no>(target+g*32+col));
        }
    });
}
}
