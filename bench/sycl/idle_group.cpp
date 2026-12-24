// Validate G25's grouped prompt GEMMs with bounded integer-valued FP16 data.
#include <strata/prefill/xmx_moe.hpp>
#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <array>
#include <numeric>

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto name=q.get_device().get_info<sycl::info::device::name>();
    if(name.find("B570")==std::string::npos || q.get_backend()!=sycl::backend::ext_oneapi_level_zero) return 2;
    namespace xmx=strata::prefill::xmx;
    if(xmx::mode()!=1 || xmx::gu_max_mean()!=2049) return 3;
    size_t checked=0;
    for(int k : {2048,512}) {
        const int n=k==2048?1024:2048;
        for(int rows : {1,97}) {
            std::array<int32_t,16> count;
            for(int e=0;e<16;e++) count[e]=rows+e;
            const int total=std::accumulate(count.begin(),count.end(),0);
            auto* w=sycl::malloc_device<uint16_t>(size_t(16)*n*k,q);
            auto* x=sycl::malloc_device<uint16_t>(total*k,q);
            auto* y=sycl::malloc_device<float>(total*n+32,q);
            if(!x||!w||!y) return 4;
            std::vector<sycl::half> hw(16*n*k,sycl::half(0)),hx(total*k);
            std::vector<float> hy(total*n+32,-12345.f);
            const uint16_t* weights[16];
            for(int e=0;e<16;e++) {
                weights[e]=w+e*n*k;
                for(int c=0;c<n;c++) hw[(e*n+c)*k+c%k]=sycl::half(e+1);
            }
            for(int t=0;t<total;t++)
                for(int j=0;j<k;j++) hx[t*k+j]=sycl::half((j+3*t)%19-9);
            q.memcpy(w,hw.data(),hw.size()*2);
            q.memcpy(x,hx.data(),hx.size()*2);
            q.memcpy(y,hy.data(),hy.size()*4);
            xmx::grouped_f16(x,weights,count.data(),16,y+16,n,k,&q);
            q.memcpy(hy.data(),y,hy.size()*4).wait_and_throw();
            sycl::free(y,q);
            sycl::free(x,q);
            sycl::free(w,q);
            for(int i=0;i<16;i++)
                if(hy[i]!=-12345.f || hy[16+total*n+i]!=-12345.f) return 5;
            int t=0;
            for(int e=0;e<16;e++)
                for(int r=0;r<count[e];r++,t++)
                    for(int c=0;c<n;c++) {
                        if(hy[16+t*n+c]!=(e+1)*((c%k+3*t)%19-9)) return 6;
                        ++checked;
                    }
        }
    }
    std::cout<<"checked "<<checked<<" "<<name<<std::endl;
}
