#include "../../../include/strata/sycl/qwen4_row_prefill.hpp"
#include "legacy.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/iq_dequant_expert.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
#include <chrono>
#include <cmath>
using namespace strata::sycl_backend::qwen4_row;

struct Device {
    sycl::queue q;
    std::vector<void*> buffers;
    uint8_t *records,*stock;
    strata::prefill::Gemm gemm;
    uint16_t *gu16,*dn16,*xs,*hh;
    float* gu;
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
        std::string err;
        if(!gemm.init_external(&q,nullptr,0,nullptr,0,err)) throw std::runtime_error(err);
        stock=allocate<uint8_t>(256*3342336);
        gu16=allocate<uint16_t>(4*1024*1024);
        dn16=allocate<uint16_t>(2*1024*1024);
        xs=allocate<uint16_t>(8192*2048);
        hh=allocate<uint16_t>(8192*512);
        gu=allocate<float>(8192*1024);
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
              const int* offset,const int* tok,const float* w,float* ref,LegacyLayer legacy) {
    static Device d;
    auto& q=d.q;
    constexpr int n=32768,hits=n*8;
    q.memcpy(d.stock,legacy.records,256*legacy.stride);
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
    bool recorded=order>=0;
    for(int block=order<0?0:-1;block<(order<0?1:3);++block) {
        for(int j=0;j<4;++j) {
            int mode=order==1?3-j:j;
            q.fill(d.bank,-12345.f,actual.size());
            q.memset(d.bank+2048,0,n*2048*4);
            q.memset(d.bad,0,4);
            q.wait_and_throw();
            auto begin=std::chrono::steady_clock::now();
            bool stock=mode==0 || mode==3;
            bool linked=mode>=2;
            int projected=0;
            if(!stock) {
                int chunk=2048;
                for(int start=0;start<n;start+=chunk)
                    prefill::prepare_bank(q,layer,std::min(chunk,n-start),d.x+size_t(start)*2048,
                                          d.signs,d.cache+start);
            }
            for(auto& slice:groups) {
                auto g=slice.g;
                int first=slice.first,rows=g.offset[g.count],count=g.padded[g.count]/8;
                q.memcpy(d.tok+first,tok+first,rows*4);
                q.memcpy(d.weights+first,w+first,rows*4);
                if(stock) {
                    strata::prefill::gather_rows16(d.x,d.tok+first,d.xs,rows,2048,&q);
                    for(int i=0;i<g.count;++i) {
                        int expert=(g.weight[i]-d.records)/Layout::stride(layer);
                        int o=g.offset[i],m=g.offset[i+1]-o;
                        auto record=d.stock+expert*legacy.stride;
                        constexpr int plane=1024*1024/32*34;
                        auto gate=d.gu16+(i%2)*2*1024*1024;
                        auto down=d.dn16+(i%2)*1024*1024;
                        strata::kernels::iq_dequant_expert_f16(legacy.gate,legacy.down,record,
                            record+plane,record+2*plane,512,2048,gate,down,&q);
                        d.gemm.f16(d.xs+o*2048,gate,d.gu+o*1024,m,1024,2048);
                        strata::prefill::swiglu_interleaved(d.gu+o*1024,d.hh+o*512,m,&q);
                        d.gemm.f16(d.hh+o*512,down,d.y+o*2048,m,2048,512);
                        if(++projected%16==0) q.wait_and_throw();
                    }
                } else {
                    auto run=[&]<int down>() {
                        prefill::grouped<2,down,32,4,128>(q,layer,g,nullptr,d.tok+first,d.signs,
                                                          d.panels,1088,d.y,d.cache);
                    };
                    if(layer<5) run.template operator()<4>();
                    else run.template operator()<2>();
                    auto bad=d.bad;
                    auto panels=d.panels;
                    q.parallel_for(sycl::range<1>(count*8),[=](sycl::id<1> i) {
                        if(panels[i[0]/8].invalid[i[0]%8])
                            sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                                sycl::access::address_space::global_space>(*bad).store(1);
                    });
                }
                if(linked) {
                    prefill::link_rows(rows,tok+first,last.data(),plan.data()+first);
                    q.memcpy(d.links+first,plan.data()+first,rows*sizeof(prefill::Link));
                    prefill::accumulate<4>(q,rows,d.links+first,d.weights+first,d.y,d.bank+2048);
                } else for(int i=0;i<g.count;++i) {
                    int o=g.offset[i];
                    strata::prefill::moe_scatter_add(d.y+o*2048,d.tok+first+o,d.weights+first+o,
                                                     d.bank+2048,g.offset[i+1]-o,2048,&q);
                }
            }
            q.wait_and_throw();
            auto elapsed=std::chrono::steady_clock::now()-begin;
            int bad=0;
            q.memcpy(&bad,d.bad,4);
            q.memcpy(actual.data(),d.bank,actual.size()*4).wait_and_throw();
            if(bad) throw std::runtime_error("activation rejected");
            if(stock && !recorded) {
                double energy=0;
                for(int i=0;i<n*2048;++i) {
                    float v=actual[i+2048];
                    legacy.repeat[i]=v;
                    energy+=double(v)*v;
                }
                if(!std::isfinite(energy) || energy<=0) throw std::runtime_error("stock energy");
                recorded=true;
            }
            for(int i=0;i<int(actual.size());++i) {
                float expected=i<2048 || i>=(n+1)*2048?-12345.f:(stock?legacy.repeat:ref)[i-2048];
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
