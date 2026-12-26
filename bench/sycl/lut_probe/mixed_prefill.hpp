#pragma once
#include "mixed_decode.hpp"
#include "qwen4_row_prefill.hpp"

namespace pp = strata::sycl_backend::qwen4_row::prefill;

template<int mask>
void project(sycl::queue& q, pp::Group group, pp::Panel* panels, uint32_t* tmp) {
    constexpr int gate=(mask&1)?compact:normal;
    constexpr int words=payload/4;
    q.parallel_for(sycl::range<1>(group.count*2*words),[=](sycl::id<1> ix) {
        int id=ix[0], slot=id/words, i=id%words, role=slot%2;
        auto base=group.weight[slot/2]+role*gate;
        uint32_t packed=reinterpret_cast<const uint32_t*>(base)[i];
        int w=i/64, lane=i%16, pack=i/16%4;
        bool lut=mask&(1<<role);
        int tag=lut?0:base[payload+16*w+lane];
        auto dst=tmp+4*words*slot;
        uint32_t hi=0;
#pragma unroll
        for(int h=0;h<2;h++) {
            uint32_t lo=0;
#pragma unroll
            for(int j=0;j<4;j++) {
                int pos=h*4+j, c=(packed>>(4*pos))&15;
                int m=c<8?7-c:c-8;
                int mag=2*m+(1<<(m>4?m-4:0));
                uint32_t v=lut?(c<8?-mag:mag):(tag>>3)*(2*c-15-(((tag&7)^4)-4));
                lo|=(v&255)<<(8*j);
                if(!lut) hi|=((v>>8)&15)<<(4*pos);
            }
            dst[128*w+32*pack+16*h+lane]=lo;
        }
        if(!lut) dst[2*words+i]=hi;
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
        bool lut=mask&(1<<role);
        Tile acc[4]={Tile(0),Tile(0),Tile(0),Tile(0)};
        if(lut) {
            for(int t=0;t<64;t++) {
                auto lo=esimd::block_load<uint32_t,128>(src+128*(strip*64+t));
#pragma unroll
                for(int b=0;b<4;b++) {
                    auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                    acc[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::s8,Precision::s8>(acc[b],lo,a);
                }
            }
        } else {
            Tile upper[4]={Tile(0),Tile(0),Tile(0),Tile(0)};
            for(int t=0;t<64;t++) {
                int w=strip*64+t;
                auto lo=esimd::block_load<uint32_t,128>(src+128*w);
                auto hi=esimd::block_load<uint32_t,64>(src+2*words+64*w);
#pragma unroll
                for(int b=0;b<4;b++) {
                    auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                    acc[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::u8,Precision::s8>(acc[b],lo,a);
                    upper[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::s4,Precision::s8>(upper[b],hi,a);
                }
            }
#pragma unroll
            for(int b=0;b<4;b++) acc[b]+=256*upper[b];
        }
        auto units=reinterpret_cast<const uint16_t*>(base+(lut?compact:normal)-2*n);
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
