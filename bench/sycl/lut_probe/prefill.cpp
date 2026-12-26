// Only reuse the seeded fixture and scalar oracle, no decode launches.
#define LUT_FIXTURE_ONLY
#include "decode.cpp"
#undef LUT_FIXTURE_ONLY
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

template<int mask>
void screen(Device& d,const Fixture& f,int rows,bool parity,uint8_t* data,
            pp::Panel* panels,uint32_t* scratch) {
    constexpr int stride=2*normal-((mask&1)+(mask>>1))*(normal-compact);
    pp::Group groups[banks];
    for(int b=0;b<banks;b++)
        for(int e=0;e<batch;e++)
            groups[b].add(data+(b*batch+e)*stride,rows);
    auto& q=d.q;
    auto submit=[&](int bank) {
        if constexpr(mask==0)
            pp::byte_product<false,false,2>(scratch,q,groups[bank],panels,nullptr);
        else project<mask>(q,groups[bank],panels,scratch);
    };
    int padded=(rows+31)&~31;
    if(parity) {
        std::vector<pp::Panel> got(batch*padded/8);
        std::vector<Hidden> hit(batch*4);
        for(int b:{0,7}) {
            q.memset(scratch,255,pp::byte_scratch_words*4);
            submit(b);
            q.memcpy(got.data(),panels,got.size()*sizeof(pp::Panel)).wait_and_throw();
            for(int e=0;e<batch;e++) for(int j=0;j<padded;j++) {
                auto& p=got[(e*padded+j)/8];
                auto& ref=hit[4*e+j%4];
                for(int role=0;role<2;role++) {
                    auto a=(role?p.up:p.gate)+j%8*n;
                    auto dst=role?ref.up:ref.gate;
                    if(j<4) std::memcpy(dst,a,n*4);
                    else if(std::memcmp(dst,a,n*4)) throw std::runtime_error("panel mismatch");
                    std::memset(a,255,n*4);
                }
            }
            f.check(hit.data(),mask,4,b);
            q.memcpy(panels,got.data(),got.size()*sizeof(pp::Panel)).wait_and_throw();
        }
        std::printf("pass %d %d\n",mask,rows);
        return;
    }
    for(int i=0;i<16;i++) submit(i%banks);
    q.wait_and_throw();
    using Clock=std::chrono::steady_clock;
    int reps=rows<=32?512:rows<=128?256:128;
    double start=cpu_us();
    auto t=Clock::now();
    for(int i=0;i<reps;i++) submit(i%banks);
    q.wait_and_throw();
    double us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    double cpu=cpu_us()-start;
    if(!(us>=5000)) throw std::runtime_error("short sample");
    std::printf("us %d %d %.6f %.6f\n",mask,rows,us/reps,cpu/reps);
}

#ifndef MIXED_PARITY
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    int order=std::stoi(argv[1]);
    if(order < -1 || order>1) return 2;
    Device d;
    auto& q=d.q;
    if(q.get_backend()!=sycl::backend::ext_oneapi_level_zero ||
       q.get_device().get_info<sycl::info::device::name>().find("B570")==std::string::npos)
        throw std::runtime_error("device");
    Fixture f;
    auto data=d.alloc<uint8_t>(f.w.size());
    auto scratch=d.alloc<uint32_t>(pp::byte_scratch_words);
    std::vector<pp::Panel> h(batch*512/8);
    for(auto& p:h) {
        std::memset(p.gate,255,sizeof p.gate);
        std::memset(p.up,255,sizeof p.up);
        for(int m=0;m<8;m++) {
            auto& x=f.x[m%4];
            p.step[m]=x.step;
            for(int t=0;t<64;t++)
                std::memcpy(p.a+64*t+8*m,x.a+8*t,32);
        }
    }
    auto panels=d.alloc<pp::Panel>(h.size());
    q.memcpy(panels,h.data(),h.size()*sizeof(pp::Panel)).wait_and_throw();
    auto run=[&]<int mask>() {
        f.upload(q,data,mask);
        for(int rows:{31,127,511}) screen<mask>(d,f,rows,order<0,data,panels,scratch);
    };
    for(int i=0;i<(order<0?4:8);i++) {
        int arm=i<4?i:7-i;
        switch(order==1?3-arm:arm) {
            case 0: run.operator()<0>(); break;
            case 1: run.operator()<1>(); break;
            case 2: run.operator()<2>(); break;
            case 3: run.operator()<3>(); break;
        }
    }
}
#endif
