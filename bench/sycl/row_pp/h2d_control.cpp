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
    auto desc=native::copy_config(q,1);
    desc.flags|=ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
    require(n%1024==0);
    auto src=sycl::aligned_alloc_host<uint32_t>(64,n,q);
    auto back=sycl::aligned_alloc_host<uint32_t>(64,n+2*edge,q);
    auto resident=sycl::aligned_alloc_device<uint32_t>(64,n,q);
    auto dst=sycl::aligned_alloc_device<uint32_t>(64,n+2*edge,q);
    require(src && back && resident && dst);
    {
        native::NativeCopyList copy(sycl::get_native<native::backend>(q.get_context()),
            sycl::get_native<native::backend>(q.get_device()),desc);
        copy.validate_endpoints(q,dst+edge,src);
        for(size_t i=0;i<n;++i) src[i]=uint32_t(i)*2654435761u;
        const size_t bytes=4*n, total=4*(n+2*edge);
        q.memcpy(resident,src,bytes).wait_and_throw();
        const std::string order="012345"+std::string(mode<2?"":mode==2?"012345234501450123":"321054105432543210");
        auto peak=Clock::duration::zero();
        for(int k=0;k<64;++k) {
            const auto t=Clock::now();
            const auto cost=Clock::now()-t;
            if(cost>peak) peak=cost;
        }
        std::cout<<"clock "<<std::chrono::duration_cast<std::chrono::nanoseconds>(peak).count()<<std::endl;
        for(char arm:order) {
            const int a=arm-'0';
            const bool gpu_output=a<=2 || a==4;
            std::memset(back,0xa5,total);
            if(gpu_output) q.memset(dst,0xa5,total).wait_and_throw();
            rusage before{},after{};
            require(getrusage(RUSAGE_SELF,&before)==0);
            const auto start=Clock::now();
            try {
                if(a==0) q.memcpy(dst+edge,src,bytes);
                if(a==1) copy.append(dst+edge,src,bytes);
                if(a==2) {
                    q.parallel_for(sycl::nd_range<1>(n/4,256),[=](sycl::nd_item<1> item) {
                        const size_t off=4*item.get_global_linear_id();
                        #pragma unroll
                        for(int j=0;j<4;++j) dst[edge+off+j]=src[off+j];
                    });
                }
                if(a==3) q.memcpy(back+edge,resident,bytes);
                if(a==4) q.memcpy(dst+edge,resident,bytes);
                if(a==5) std::memcpy(back+edge,src,bytes);
                const auto issued=Clock::now();
                if(a==1) copy.wait();
                else if(a!=5) q.wait_and_throw();
                const auto done=Clock::now();
                require(getrusage(RUSAGE_SELF,&after)==0);
                std::cout<<"path "<<a<<" "<<bytes<<" "
                         <<std::chrono::duration<double,std::micro>(issued-start).count()<<" "
                         <<std::chrono::duration<double,std::micro>(done-start).count()/1000<<" "
                         <<micros(after.ru_utime)-micros(before.ru_utime)<<" "
                         <<micros(after.ru_stime)-micros(before.ru_stime)<<" "
                         <<after.ru_nvcsw-before.ru_nvcsw<<" "<<after.ru_nivcsw-before.ru_nivcsw<<std::endl;
                if(gpu_output) q.memcpy(back,dst,total).wait_and_throw();
            } catch(...) {
                strata::sycl_backend::checked_cleanup([&] { q.wait_and_throw(); copy.wait(); },
                    [] {}, "prefill direction drain");
                throw;
            }
            for(size_t i=0;i<edge;++i)
                require(back[i]==0xa5a5a5a5u && back[n+edge+i]==0xa5a5a5a5u);
            for(size_t i=0;i<n;++i)
                require(back[edge+i]==uint32_t(i)*2654435761u);
        }
    }
    sycl::free(resident,q);
    sycl::free(back,q);
    sycl::free(dst,q);
    sycl::free(src,q);
    std::cout<<"PASS"<<std::endl;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    std::_Exit(1);
}
