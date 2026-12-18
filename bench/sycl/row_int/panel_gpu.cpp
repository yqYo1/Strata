#include "../../../include/strata/sycl/qwen4_row_prefill.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
#include <chrono>
#include <cmath>
using namespace strata::sycl_backend::qwen4_row;

struct Device {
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
        records=allocate<uint8_t>(32*Layout::stride(5));
        x=allocate<uint16_t>(1024*2048);
        tok=allocate<int>(8192);
        signs=allocate<float>(Layout::sign_count);
        panels=allocate<prefill::Panel>(1088);
        bank=allocate<float>(1026*2048);
        weights=allocate<float>(8192);
        links=allocate<prefill::Link>(8192);
        y=allocate<float>(8194*2048);
    }
    uint16_t* x;
    int* tok;
    float *signs,*y,*bank,*weights;
    prefill::Link* links;
    prefill::Panel* panels;
    ~Device() {
        q.wait();
        for(auto p:buffers) sycl::free(p,q);
    }
};

// One submission per slice, one FMA per channel.
template<int lanes>
static void serial(sycl::queue& q,prefill::Group g,const int* tok,const float* w,
                   const float* rows,float* bank) {
    for(int e=0;e<g.count;++e) {
        int start=g.offset[e],n=g.offset[e+1]-start;
        q.parallel_for(sycl::nd_range<1>(n*(2048/lanes),256),[=](sycl::nd_item<1> it) {
            int i=it.get_global_linear_id(),r=start+i/(2048/lanes);
            int d=(i%(2048/lanes))*lanes;
            auto dst=bank+size_t(tok[r])*2048+d;
            sycl::vec<float,lanes> a,x;
            a.load(0,dst);
            x.load(0,rows+size_t(r)*2048+d);
            a=sycl::fma(sycl::vec<float,lanes>(w[r]),x,a);
            a.store(0,dst);
        });
    }
}

void panel_gpu(int order,int layer,int shape,const int* width,const uint8_t* const* records,
               const float* signs,const uint16_t* x,const int* tok,const float* expected,
               const int8_t* codes,const float* steps) {
    static Device d;
    auto& q=d.q;
    prefill::Group g;
    for(int e=0;e<16;++e) {
        auto rec=d.records+(31-2*e)*Layout::stride(5);
        g.add(rec,width[e]);
        q.memcpy(rec,records[e],Layout::stride(layer));
    }
    int n=g.offset[16], count=g.padded[16]/8;
    q.memcpy(d.x,x,1024*2048*2);
    q.memcpy(d.tok,tok,n*4);
    q.memcpy(d.signs,signs,Layout::sign_count*4);
    std::vector<float> y((n+2)*2048);
    std::vector<prefill::Panel> panels(count);
    if(order>=0) std::printf("us %d %d",layer,shape);
    int reps=order<0?1:(shape==32?16:3);
    std::vector<int> last(1024,-1);
    std::vector<prefill::Link> host(n*reps);
    std::vector<float> w(n),ref(1026*2048,0.03125f),actual(ref.size());
    for(int i=0;i<n;++i) w[i]=float(3+i*53%157)/713.f;
    q.memcpy(d.weights,w.data(),n*4);
    for(int rep=0;rep<reps;++rep) for(int i=0;i<n;++i)
        for(int k=0;k<2048;++k) {
            auto& v=ref[(tok[i]+1)*2048+k];
            v=std::fma(w[i],expected[i*2048+k],v);
        }
    auto project=[&] {
        auto run=[&]<int down>() {
            prefill::grouped<2,down,32,4>(q,layer,g,d.x,d.tok,d.signs,d.panels,count,d.y+2048);
        };
        if(layer<5) run.template operator()<4>();
        else if(shape==32) run.template operator()<1>();
        else run.template operator()<2>();
    };
    for(int block=order<0?0:-1;block<(order<0?1:4);++block) {
        for(int j=0;j<4;++j) {
            int mode=((order&1)?3-j:j);
            q.fill(d.bank,0.03125f,ref.size());
            q.fill(d.y,-12345.f,y.size());
            q.memset(d.panels,255,count*sizeof(prefill::Panel));
            q.wait_and_throw();
            auto begin=std::chrono::steady_clock::now();
            for(int rep=0;rep<reps;++rep) {
                project();
                if(mode==1 || mode==2) {
                    auto plan=host.data()+rep*n;
                    prefill::link_rows(n,tok,last.data(),plan);
                    q.memcpy(d.links,plan,n*sizeof(prefill::Link));
                    if(mode==1) prefill::accumulate<4>(q,n,d.links,d.weights,d.y+2048,d.bank+2048);
                    else prefill::accumulate<8>(q,n,d.links,d.weights,d.y+2048,d.bank+2048);
                } else if(mode==0) serial<4>(q,g,d.tok,d.weights,d.y+2048,d.bank+2048);
                else serial<8>(q,g,d.tok,d.weights,d.y+2048,d.bank+2048);
            }
            q.wait_and_throw();
            auto elapsed=std::chrono::steady_clock::now()-begin;
            if(order>=0 && block>=0)
                std::printf(" %.3f",std::chrono::duration<double,std::micro>(elapsed).count()/reps);
            q.memcpy(actual.data(),d.bank,actual.size()*4).wait_and_throw();
            if(std::memcmp(actual.data(),ref.data(),actual.size()*4))
                throw std::runtime_error("ordered scatter");
            q.memcpy(y.data(),d.y,y.size()*4);
            q.memcpy(panels.data(),d.panels,count*sizeof(prefill::Panel)).wait_and_throw();
            for(int e=0;e<16;++e) for(int i=0;i<width[e];++i) {
                int r=g.offset[e]+i,m=i%8;
                auto& p=panels[(g.padded[e]+i)/8];
                if(p.invalid[m] || std::memcmp(steps+r,p.step+m,4))
                    throw std::runtime_error("panel scale");
                for(int t=0;t<16;++t)
                    if(std::memcmp(codes+r*512+32*t,p.a+(8*t+m)*8,32))
                        throw std::runtime_error("panel codes");
            }
            for(int i=0;i<int(y.size());++i) {
                float ref=i<2048 || i>=(n+1)*2048?-12345.f:expected[i-2048];
                if(std::memcmp(&ref,&y[i],4)) {
                    std::fprintf(stderr,"L%d M%d mode %d index %d %a %a\n",layer,shape,mode,i,ref,y[i]);
                    throw std::runtime_error("panel output");
                }
            }
        }
    }
    if(order>=0) std::puts("");
}
