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
    const size_t unit = mode ? (1u << 18) : 256u;
    const size_t edge = 16, n = 448*unit, shift = 1024;
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        if(errors.size()) std::rethrow_exception(*errors.begin());
    },sycl::property::queue::in_order{});
    require(q.get_device().get_info<sycl::info::device::name>().find("B570")!=std::string::npos);
    auto desc=native::copy_config(q,1);
    desc.flags|=ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY;
    require(n%1024==0);
    auto src=sycl::aligned_alloc_host<uint32_t>(64,n+shift,q);
    auto back=sycl::aligned_alloc_host<uint32_t>(64,n+2*edge,q);
    auto dst=sycl::aligned_alloc_device<uint32_t>(64,n+2*edge,q);
    require(src && back && dst);
    {
        native::NativeCopyList copy(sycl::get_native<native::backend>(q.get_context()),
            sycl::get_native<native::backend>(q.get_device()),desc);
        copy.validate_endpoints(q,dst+edge,src);
        for(size_t i=0;i<n+shift;++i) src[i]=uint32_t(i)*2654435761u;
        const size_t bytes=4*n, total=4*(n+2*edge);
        const std::string order="01234567"+std::string(mode<2?"":mode==2?"012345672345670145670123":"321076541076543276543210");
        for(char arm:order) {
            const int a=arm-'0';
            const bool hot = a==2 || a==4 || a==6;
            const size_t width = (a==0 || a==7) ? n : (a<=2 ? 2 : a<=4 ? 16 : 64)*unit;
            const size_t skip = a==7 ? shift : 0;
            require(n%width==0);
            q.memset(dst,0xa5,total).wait_and_throw();
            rusage before{},after{};
            require(getrusage(RUSAGE_SELF,&before)==0);
            const auto start=Clock::now();
            try {
                for(size_t j=0;j<n;j+=width)
                    copy.append(dst+edge+j,src+skip+(hot ? 0 : j),width*4);
                const auto issued=Clock::now();
                copy.wait();
                const auto done=Clock::now();
                require(getrusage(RUSAGE_SELF,&after)==0);
                std::cout<<"path "<<a<<" "<<bytes<<" "
                         <<std::chrono::duration<double,std::micro>(issued-start).count()<<" "
                         <<std::chrono::duration<double,std::micro>(done-start).count()/1000<<" "
                         <<micros(after.ru_utime)-micros(before.ru_utime)<<" "
                         <<micros(after.ru_stime)-micros(before.ru_stime)<<" "
                         <<after.ru_nvcsw-before.ru_nvcsw<<" "<<after.ru_nivcsw-before.ru_nivcsw<<std::endl;
                q.memcpy(back,dst,total).wait_and_throw();
            } catch(...) {
                strata::sycl_backend::checked_cleanup([&] { q.wait_and_throw(); copy.wait(); },
                    [] {}, "prefill direction drain");
                throw;
            }
            for(size_t i=0;i<edge;++i)
                require(back[i]==0xa5a5a5a5u && back[n+edge+i]==0xa5a5a5a5u);
            for(size_t j=0;j<n;j+=width)
                for(size_t i=0;i<width;++i)
                    require(back[edge+j+i]==uint32_t((hot?0:j)+skip+i)*2654435761u);
        }
    }
    sycl::free(back,q);
    sycl::free(dst,q);
    sycl::free(src,q);
    std::cout<<"PASS"<<std::endl;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    std::_Exit(1);
}
