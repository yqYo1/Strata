#pragma once
// Mixed TG projection and device storage for the parity harness.
#include "qwen4_row_device.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::sycl_backend::qwen4_row;
using namespace strata::sycl_backend::qwen4_row::decode;
constexpr int n=512, k=2048, blocks=64, batch=16;
constexpr int payload=n*k/2, compact=payload+2*n;
constexpr int normal=Layout::gate_bytes;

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

template<int mask,int M>
void launch(sycl::queue& q,const uint8_t* data,Plan plan,Scratch mem,size_t stride) {
    constexpr int g=mask&1?compact:normal;
    q.parallel_for(sycl::nd_range<1>(batch*64,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), e=id/64, strip=id%32, role=(id/32)&1;
        auto base=data+e*stride+role*g;
        if(mask&(1<<role)) compact_tile<M>(e*M,strip,role,base,plan,mem);
        else tile<false,false,M>(e*M,strip,role,base,plan,mem,nullptr);
    });
}

struct Device {
    sycl::queue q{sycl::gpu_selector_v,[](sycl::exception_list errors) {
        for(auto& err:errors) std::rethrow_exception(err);
    },sycl::property::queue::in_order{}};
    std::vector<void*> allocated;
    template<class T> T* alloc(size_t count) {
        auto ptr=sycl::aligned_alloc_device<T>(64,count,q);
        if(!ptr) throw std::bad_alloc();
        allocated.push_back(ptr);
        return ptr;
    }
    ~Device() { q.wait(); for(auto p:allocated) sycl::free(p,q); }
};
