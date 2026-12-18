#include "../../../include/strata/sycl/qwen4_row_prefill.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
#include <chrono>
#include <cmath>
using namespace strata::sycl_backend::qwen4_row;

namespace strata::sycl_backend::qwen4_row::prefill {
template<bool down,bool six,int reuse,bool share>
inline void byte_product(uint32_t* scratch,sycl::queue& q,Group group,Panel* panels,float* output) {
    // One word per four consecutive K coefficients in each byte plane.
    // Slot indices are local to the group and consumed on the same queue.
    constexpr int words=Layout::weights/4, roles=down?1:2;
    q.parallel_for(sycl::range<1>(group.count*roles*words),[=](sycl::id<1> id) {
        int idx=id[0], slot=idx/words, i=idx%words;
        int role=down?2:slot%roles;
        auto base=group.weight[slot/roles]+role*Layout::gate_bytes;
        auto low=reinterpret_cast<const uint32_t*>(base);
        auto high=reinterpret_cast<const uint32_t*>(base+Layout::weights/2);
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        int w=i/128, lane=i%16, pack=i/16%8;
        int tag=tags[16*w+lane], bias=((tag&7)^4)-4;
        uint32_t lo=low[64*w+16*(pack/2)+lane]>>(16*(pack%2));
        uint32_t hi=six?high[32*w+16*(pack/4)+lane]>>(8*(pack%4)):0;
        uint32_t l=0,u=0;
#pragma unroll
        for(int j=0;j<4;++j) {
            int v=int((lo>>(4*j))&15);
            if constexpr(six) v+=16*(int(((hi>>(2*j))&3)^2)-2);
            uint32_t c=(tag>>3)*(2*v+(six?1-4*bias:-15-bias));
            l|=(c&255)<<(8*j);
            u|=((c>>8)&255)<<(8*j);
        }
        scratch[2*slot*words+i]=l;
        scratch[(2*slot+1)*words+i]=u;
    });
    static_assert(reuse==1 || reuse==2 || reuse==4);
    constexpr int strips=down?128:32, tasks=down?strips:2*strips;
    constexpr int groups=(down?512:2048)/32;
    using Row=esimd::simd<int32_t,16>;
    using Tile=esimd::simd<int32_t,128>;
    q.parallel_for(sycl::nd_range<1>(group.padded[group.count]/(8*reuse)*tasks,8),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id();
        if constexpr(share) {
            // Transpose each complete 8 x tasks rectangle. The final
            // partial rectangle keeps the original one-to-one mapping.
            int base=id/(8*tasks)*(8*tasks);
            if(base+8*tasks<=group.padded[group.count]/(8*reuse)*tasks) {
                int local=id-base;
                id=base+(local%8)*tasks+local/8;
            }
        }
        int strip=id%strips, role=down?2:(id%tasks)/strips;
        int j=id/tasks*8*reuse, e=group.owner(j);
        int r=j-group.padded[e]+group.offset[e];
        if(r>=group.offset[e+1]) return;
        auto base=group.weight[e]+role*Layout::gate_bytes;
        auto p=panels+j/8;
        auto low=scratch+2*(roles*e+(down?0:role))*words;
        auto high=low+words;
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        auto units=reinterpret_cast<const uint16_t*>(tags+Layout::tag_bytes);
        Tile acc[reuse],upper[reuse];
#pragma unroll
        for(int b=0;b<reuse;++b) acc[b]=upper[b]=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto lo=esimd::block_load<uint32_t,128>(low+128*w);
            auto hi=esimd::block_load<uint32_t,128>(high+128*w);
#pragma unroll
            for(int b=0;b<reuse;++b) {
                auto a=esimd::block_load<int32_t,64>(p[b].a+64*t);
                acc[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::u8,Precision::s8>(acc[b],lo,a);
                upper[b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                    Precision::s8,Precision::s8>(upper[b],hi,a);
            }
        }
#pragma unroll
        for(int b=0;b<reuse;++b) acc[b]+=256*upper[b];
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

}

struct Device {
    uint32_t* scratch;
    sycl::queue q;
    std::vector<void*> buffers;
    uint8_t* records;
    template<class T> T* allocate(int count) {
        auto p=sycl::aligned_alloc_device<T>(64,count,q);
        if(!p) throw std::bad_alloc();
        buffers.push_back(p);
        return p;
    }
    Device():q(sycl::gpu_selector_v,[](sycl::exception_list list) {
        for(auto& e:list) std::rethrow_exception(e);
    },sycl::property::queue::in_order{}) {
        if(q.get_backend()!=sycl::backend::ext_oneapi_level_zero ||
           q.get_device().get_info<sycl::info::device::name>().find("B570")==std::string::npos)
            throw std::runtime_error("unexpected device");
        scratch=allocate<uint32_t>(16*Layout::weights);
        records=allocate<uint8_t>(256*Layout::stride(5));
        x=allocate<uint16_t>(32768*2048);
        tok=allocate<int>(32768*8);
        signs=allocate<float>(Layout::sign_count);
        panels=allocate<prefill::Panel>(1088);
        bank=allocate<float>(32770*2048);
        weights=allocate<float>(32768*8);
        links=allocate<prefill::Link>(32768*8);
        cache=allocate<prefill::Token>(32768);
        bad=allocate<int>(1);
        y=allocate<float>(8194*2048);
    }
    uint16_t* x;
    int *tok,*bad;
    prefill::Token* cache;
    float *signs,*y,*bank,*weights;
    prefill::Link* links;
    prefill::Panel* panels;
    ~Device() {
        q.wait();
        for(auto p:buffers) sycl::free(p,q);
    }
};


void live_gpu(int order,int layer,const uint8_t* records,const float* signs,const uint16_t* x,
              const int* offset,const int* tok,const float* w,float* ref) {
    static Device d;
    auto& q=d.q;
    constexpr int n=32768,hits=n*8;
    q.memcpy(d.records,records,256*Layout::stride(layer));
    q.memcpy(d.x,x,size_t(n)*2048*2);
    q.memcpy(d.signs,signs,Layout::sign_count*4);
    std::vector<int> last(n,-1);
    std::vector<prefill::Link> plan(hits);
    std::vector<float> actual((n+2)*2048);
    struct Slice { int first; prefill::Group g; };
    std::vector<Slice> groups;
    int padded=0;
    for(int e=0;e<256;++e) {
        for(int start=offset[e];start<offset[e+1];) {
            int rows=std::min(8192,offset[e+1]-start);
            if(groups.empty() || groups.back().g.count==16 || start+rows-groups.back().first>8192)
                groups.push_back({start,{}});
            groups.back().g.add(d.records+e*Layout::stride(layer),rows);
            padded+=(rows+31)&~31;
            start+=rows;
        }
    }
    std::printf("layer %d groups %zu padded %d",layer,groups.size(),padded);
    for(int block=order<0?0:-1;block<(order<0?1:3);++block) {
        for(int j=0;j<4;++j) {
            int mode=(order&1)?3-j:j;
            q.fill(d.bank,-12345.f,actual.size());
            q.memset(d.bank+2048,0,n*2048*4);
            q.memset(d.bad,0,4);
            q.wait_and_throw();
            auto begin=std::chrono::steady_clock::now();
            {
                constexpr int chunk=2048;
                for(int start=0;start<n;start+=chunk)
                    prefill::prepare_bank(q,layer,std::min(chunk,n-start),d.x+size_t(start)*2048,
                                          d.signs,d.cache+start);
            }
            for(auto& slice:groups) {
                auto g=slice.g;
                int first=slice.first,rows=g.offset[g.count],count=g.padded[g.count]/8;
                q.memcpy(d.tok+first,tok+first,rows*4);
                q.memcpy(d.weights+first,w+first,rows*4);
                auto panels_out=d.panels;
                auto sign=d.signs+layer*2560;
                prefill::gather<128>(q,g,d.tok+first,d.cache,panels_out);
                if(mode&1) prefill::byte_product<false,false,4,true>(d.scratch,q,g,panels_out,d.y);
                else prefill::byte_product<false,false,4,false>(d.scratch,q,g,panels_out,d.y);
                prefill::pack<true,32,4>(q,g,nullptr,d.tok+first,sign+2048,panels_out);
                auto project=[&]<bool six>() {
                    if(mode&2) prefill::byte_product<true,six,4,true>(d.scratch,q,g,panels_out,d.y);
                    else prefill::byte_product<true,six,4,false>(d.scratch,q,g,panels_out,d.y);
                };
                if(layer<5) project.template operator()<false>();
                else project.template operator()<true>();
                prefill::link_rows(rows,tok+first,last.data(),plan.data()+first);
                q.memcpy(d.links+first,plan.data()+first,rows*sizeof(prefill::Link));
                prefill::accumulate<4>(q,rows,d.links+first,d.weights+first,d.y,d.bank+2048);
                auto bad=d.bad;
                auto panels=d.panels;
                q.parallel_for(sycl::range<1>(count*8),[=](sycl::id<1> i) {
                    if(panels[i[0]/8].invalid[i[0]%8])
                        sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(*bad).store(1);
                });
            }
            q.wait_and_throw();
            auto elapsed=std::chrono::steady_clock::now()-begin;
            int bad=0;
            q.memcpy(&bad,d.bad,4);
            q.memcpy(actual.data(),d.bank,actual.size()*4).wait_and_throw();
            if(bad) throw std::runtime_error("activation rejected");
            for(int i=0;i<int(actual.size());++i) {
                float expected=i<2048 || i>=(n+1)*2048?-12345.f:ref[i-2048];
                if(!std::isfinite(expected) || std::memcmp(&expected,&actual[i],4)) {
                    std::fprintf(stderr,"L%d mode %d index %d %a %a\n",layer,mode,i,expected,actual[i]);
                    throw std::runtime_error("live scatter");
                }
            }
            if(block>=0 && order>=0)
                std::printf(" %.3f",std::chrono::duration<double,std::micro>(elapsed).count());
        }
    }
    std::puts("");
    std::fflush(stdout);
}
