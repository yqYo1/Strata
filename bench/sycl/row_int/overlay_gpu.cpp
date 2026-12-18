#include "../../../include/strata/sycl/qwen4_row_device.hpp"
#include <cstring>
#include <vector>
#include <cstdio>
using namespace strata::sycl_backend::qwen4_row;

struct Device {
    sycl::queue q;
    std::vector<void*> buffers;
    uint8_t* records;
    float *signs,*input,*output;
    decode::DeviceJob* jobs;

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
        records=allocate<uint8_t>(Layout::stride(5));
        signs=allocate<float>(Layout::sign_count);
        input=allocate<float>(8192);
        output=allocate<float>(8192);
        jobs=allocate<decode::DeviceJob>(1);
    }
    ~Device() {
        q.wait();
        for(auto p:buffers) sycl::free(p,q);
    }
};

void validate_gpu(int layer,const uint8_t* record,const float* signs,const float* input,
                  const float* expected,const int8_t* codes,const float* steps) {
    static Device d;
    auto& q=d.q;
    q.memcpy(d.records,record,Layout::stride(layer));
    q.memcpy(d.input,input,8192*sizeof(float));
    q.memcpy(d.signs,signs,Layout::sign_count*sizeof(float));
    q.memset(d.output,255,8192*sizeof(float));
    q.memset(d.jobs,255,sizeof(decode::DeviceJob));
    decode::four_rows(q,layer,1,d.records,d.signs,d.input,d.jobs,d.output);
    decode::DeviceJob host;
    float actual[8192];
    q.memcpy(&host,d.jobs,sizeof(host));
    q.memcpy(actual,d.output,sizeof(actual)).wait_and_throw();
    for(int m=0;m<4;++m) {
        if(host.invalid[m]) throw std::runtime_error("invalid activation");
        if(std::memcmp(steps+m,host.step+m,4)) {
            std::fprintf(stderr,"step layer %d row %d %a %a\n",layer,m,steps[m],host.step[m]);
            throw std::runtime_error("step");
        }
        for(int t=0;t<16;++t)
            if(std::memcmp(codes+512*m+32*t,host.a+(t*4+m)*8,32))
                throw std::runtime_error("A8");
    }
    for(int i=0;i<8192;++i) if(std::memcmp(actual+i,expected+i,4)) {
        std::fprintf(stderr,"output layer %d index %d %a %a\n",layer,i,expected[i],actual[i]);
        throw std::runtime_error("output");
    }
}
