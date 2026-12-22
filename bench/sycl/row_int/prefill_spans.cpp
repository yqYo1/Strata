// Independent prefill copy scheduling fixture. No inference dispatch.
#include "strata/sycl/native_copy_list.hpp"
#include <chrono>
#include <cstring>
#include <iostream>

namespace native = strata::sycl_backend::native_copy;
using Clock = std::chrono::steady_clock;
static void require(bool ok) {
    if (!ok) throw std::runtime_error("prefill spans invariant");
}

#include <vector>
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
    auto src=sycl::aligned_alloc_host<uint32_t>(64,n+18*stride,q);
    auto dst=sycl::aligned_alloc_device<uint32_t>(64,n+2*edge,q);
    require(src && dst);
    {
        native::NativeCopyList copy(sycl::get_native<native::backend>(q.get_context()),
            sycl::get_native<native::backend>(q.get_device()),desc);
        copy.validate_endpoints(q,dst+edge,src);
        std::vector<uint32_t> back(n+2*edge);
        for(size_t i=0;i<n+18*stride;++i) src[i]=uint32_t(i)*2654435761u;
        for(int direct:{0,1}) {
            std::string order="012";
            if(mode>=2) order+=mode==2?"012120201":"102021210";
            for(char arm:order) {
                const size_t spans=arm=='0'?1:arm=='1'?14:19;
                q.memset(dst,0xa5,back.size()*4).wait_and_throw();
                auto start=Clock::now();
                try {
                    for(size_t i=0;i<spans;++i) {
                        const size_t a=(240*i/spans)*stride,b=(240*(i+1)/spans)*stride;
                        auto from=src+a+i*stride;
                        if(direct) copy.append(dst+edge+a,from,(b-a)*4);
                        else q.memcpy(dst+edge+a,from,(b-a)*4);
                    }
                    auto issued=Clock::now();
                    if(direct) copy.wait();
                    else q.wait_and_throw();
                    auto done=Clock::now();
                    std::cout<<"span "<<direct<<" "<<arm<<" "
                             <<std::chrono::duration<double,std::micro>(issued-start).count()<<" "
                             <<std::chrono::duration<double,std::micro>(done-start).count()/1000<<std::endl;
                    q.memcpy(back.data(),dst,back.size()*4).wait_and_throw();
                } catch(...) {
                    strata::sycl_backend::checked_cleanup([&] { q.wait_and_throw(); copy.wait(); },
                        [] {}, "prefill span drain");
                    throw;
                }
                for(size_t i=0;i<edge;++i)
                    require(back[i]==0xa5a5a5a5u && back[n+edge+i]==0xa5a5a5a5u);
                for(size_t j=0;j<240;++j) {
                    const size_t base=(j+((j+1)*spans-1)/240)*stride;
                    for(size_t k=0;k<stride;++k)
                        require(back[edge+j*stride+k]==uint32_t(base+k)*2654435761u);
                }
            }
        }
    }
    sycl::free(dst,q);
    sycl::free(src,q);
    std::cout<<"PASS"<<std::endl;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    std::_Exit(1);
}
