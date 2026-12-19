// Independent prefill copy scheduling fixture. No inference dispatch.
#include "strata/sycl/native_copy_list.hpp"
#include <chrono>
#include <cstring>
#include <iostream>

namespace native = strata::sycl_backend::native_copy;
using Clock = std::chrono::steady_clock;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("prefill overlap invariant");
}

static uint32_t transform(uint32_t v) {
    for (int i=0;i<1024;++i) v=(v^(v>>13))*1664525u+1013904223u;
    return v;
}

int main(int argc,char** argv) try {
    require(argc==2 && std::strlen(argv[1])==1);
    const int mode=argv[1][0]-'0';
    require(mode>=0 && mode<=3);
    const bool small=mode==0;
    const size_t n=small?64:1u<<26, edge=16, width=small?1024:1u<<20;
    const int passes=small?1:48, repeats=small?1:4;
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        if(errors.size()) std::rethrow_exception(*errors.begin());
    },sycl::property::queue::in_order{});
    require(q.get_device().get_info<sycl::info::device::name>().find("B570")!=std::string::npos);
    auto desc=native::copy_config(q,1);
    desc.flags|=ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
    auto src=sycl::aligned_alloc_host<uint32_t>(64,n+2*edge,q);
    auto dst=sycl::aligned_alloc_device<uint32_t>(64,n+2*edge,q);
    auto work=sycl::malloc_device<uint32_t>(width,q);
    require(src && dst && work);
    {
        native::NativeCopyList copy(sycl::get_native<native::backend>(q.get_context()),
            sycl::get_native<native::backend>(q.get_device()),desc);
        copy.validate_endpoints(q,dst+edge,src+edge);
        std::vector<uint32_t> back(n+2*edge), result(width), seeds(width), oracle(1024);
        for(size_t i=0;i<width;++i) seeds[i]=i%1024;
        for(size_t i=0;i<n+2*edge;++i) src[i]=uint32_t(i)*2654435761u;
        std::cout<<"queues 0 1 bytes "<<n*4<<" passes "<<passes<<" repeat "<<repeats<<std::endl;
        for(size_t i=0;i<oracle.size();++i) oracle[i]=i;
        for(int k=0;k<passes*repeats;++k)
            for(auto& v:oracle) v=transform(v);
        auto t0=Clock::now();
        for(int i=0;i<10000;++i) (void)Clock::now();
        const double overhead=std::chrono::duration<double,std::nano>(Clock::now()-t0).count()/10000;
        require(overhead>0 && overhead<1000);
        std::cout<<"clock "<<overhead<<std::endl;
        auto batch=[&](int arm,int seq) {
          try {
            q.memset(dst,0xa5,back.size()*4);
            q.memcpy(work,seeds.data(),width*4).wait_and_throw();
            src[edge]=unsigned(seq);
            auto start=Clock::now();
            for(int r=0;r<repeats;++r) {
                src[edge+n-1]=unsigned(r);
                if(arm==0) q.memcpy(dst+edge,src+edge,n*4);
                else copy.append(dst+edge,src+edge,n*4);
                if(arm==1) copy.wait();
                for(int k=0;k<passes;++k)
                    q.parallel_for(sycl::range<1>(width),[=](sycl::id<1> id) {
                        work[id[0]]=transform(work[id[0]]);
                    });
                q.wait_and_throw();
                if(arm==2) copy.wait();
            }
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            q.memcpy(back.data(),dst,back.size()*4);
            q.memcpy(result.data(),work,width*4).wait_and_throw();
            for(size_t i=0;i<back.size();++i) {
                require(back[i]==((i<edge || i>=n+edge)?0xa5a5a5a5u:src[i]));
                if(i!=edge && i!=edge+n-1) require(src[i]==uint32_t(i)*2654435761u);
            }
            for(size_t i=0;i<width;++i) require(result[i]==oracle[i%1024]);
            std::cout<<"batch "<<seq<<" "<<arm<<" "<<ms<<std::endl;
            require(mode<2 || seq<3 || ms>=100);
          } catch(...) {
            // Keep host owners live until the last possible queue read.
            strata::sycl_backend::checked_cleanup([&] { q.wait_and_throw(); copy.wait(); },
                [] {}, "prefill overlap drain");
            throw;
          }
        };
        int seq=0;
        for(char a:std::string("012")) batch(a-'0',seq++);
        if(mode>=2)
            for(char a:std::string(mode==2?"012120201":"102021210")) batch(a-'0',seq++);
    }
    sycl::free(work,q);
    sycl::free(dst,q);
    sycl::free(src,q);
    std::cout<<"PASS"<<std::endl;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    std::_Exit(1);
}
