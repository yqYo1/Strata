// Independent prefill memory direction fixture. No inference dispatch.
#include "strata/sycl/native_copy_list.hpp"
#include <chrono>
#include <cstring>
#include <iostream>

namespace native = strata::sycl_backend::native_copy;
using Clock = std::chrono::steady_clock;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("copy direction invariant");
}

#include <cstdlib>
#include <sys/resource.h>

static int64_t micros(const timeval& t) {
    return t.tv_sec*1000000LL + t.tv_usec;
}
int main(int argc,char** argv) try {
    require(argc==2 && std::strlen(argv[1])==1);
    const int mode=argv[1][0]-'0';
    require(mode>=0 && mode<=3);
    const size_t stride=mode?1920*256:64, edge=16, n=240*stride;
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        if(errors.size()) std::rethrow_exception(*errors.begin());
    },sycl::property::queue::in_order{});
    require(q.get_device().get_info<sycl::info::device::name>().find("B570")!=std::string::npos);
    require(n%1024==0);
    auto src=sycl::aligned_alloc_host<uint32_t>(64,n,q);
    auto back=sycl::aligned_alloc_host<uint32_t>(64,n+2*edge,q);
    auto host = static_cast<uint32_t*>(std::aligned_alloc(64,n*4));
    auto local = static_cast<uint32_t*>(std::aligned_alloc(64,(n+2*edge)*4));
    auto dst=sycl::aligned_alloc_device<uint32_t>(64,n+2*edge,q);
    require(src && back && host && local && dst);
    {
        for(size_t i=0;i<n;++i) src[i]=host[i]=uint32_t(i)*2654435761u;
        const size_t bytes=4*n, total=4*(n+2*edge);
        const std::string order="012345"+std::string(mode<2?"":mode==2?"012345234501450123":"321054105432543210");
        for(char arm:order) {
            const int a=arm-'0';
            const bool gpu_output=a<2;
            const uint32_t *from=(a==1 || a==3 || a==4) ? host : src;
            uint32_t *out=(a==2 || a==4) ? local : back;
            std::memset(out,0xa5,total);
            if(gpu_output) q.memset(dst,0xa5,total).wait_and_throw();
            rusage before{},after{};
            require(getrusage(RUSAGE_SELF,&before)==0);
            const auto start=Clock::now();
            try {
                if(gpu_output) q.memcpy(dst+edge,from,bytes);
                else std::memcpy(out+edge,from,bytes);
                const auto issued=Clock::now();
                if(gpu_output) q.wait_and_throw();
                const auto done=Clock::now();
                require(getrusage(RUSAGE_SELF,&after)==0);
                std::cout<<"path "<<a<<" "<<bytes<<" "
                         <<std::chrono::duration<double,std::micro>(issued-start).count()<<" "
                         <<std::chrono::duration<double,std::micro>(done-start).count()/1000<<" "
                         <<micros(after.ru_utime)-micros(before.ru_utime)<<" "
                         <<micros(after.ru_stime)-micros(before.ru_stime)<<" "
                         <<after.ru_nvcsw-before.ru_nvcsw<<" "<<after.ru_nivcsw-before.ru_nivcsw<<std::endl;
                if(gpu_output) q.memcpy(out,dst,total).wait_and_throw();
            } catch(...) {
                strata::sycl_backend::checked_cleanup([&] { q.wait_and_throw(); },
                    [] {}, "prefill direction drain");
                throw;
            }
            for(size_t i=0;i<edge;++i)
                require(out[i]==0xa5a5a5a5u && out[n+edge+i]==0xa5a5a5a5u);
            for(size_t i=0;i<n;++i)
                require(out[edge+i]==uint32_t(i)*2654435761u);
        }
    }
    std::free(host);
    std::free(local);
    sycl::free(back,q);
    sycl::free(dst,q);
    sycl::free(src,q);
    std::cout<<"PASS"<<std::endl;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    std::_Exit(1);
}
