#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
constexpr auto keep = sycl::ext::oneapi::level_zero::ownership::keep;
static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
#define ZE(expr) do { auto result = (expr); if (result != ZE_RESULT_SUCCESS) { \
    std::fprintf(stderr, "%s failed %x\n", #expr, unsigned(result)); std::abort(); } } while(0)

int main(int argc, char **argv) {
    check(argc==3,"args");
    const auto clock_begin=Clock::now();
    for(int i=0;i<1000;++i) (void)Clock::now();
    check(Clock::now()-clock_begin<std::chrono::milliseconds(1),"timer overhead");
    const int order=std::stoi(argv[2]);
    std::ifstream stream(argv[1],std::ios::binary);
    std::vector<uint8_t> image((std::istreambuf_iterator<char>(stream)),{});
    check(!image.empty(),"module");
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors){
        if (errors.size()) std::abort();
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    check(name.find("B570")!=std::string::npos && q.get_backend()==backend,"device");
    std::printf("%s order %d\n",name.c_str(),order);
    auto context=q.get_context();
    auto device=sycl::get_native<backend>(q.get_device());
    auto ctx=sycl::get_native<backend>(context);
    uint32_t n=0;
    ZE(zeDeviceGetCommandQueueGroupProperties(device,&n,nullptr));
    std::vector<ze_command_queue_group_properties_t> props(n);
    for(auto &p:props) p.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE(zeDeviceGetCommandQueueGroupProperties(device,&n,props.data()));
    check(n && (props[0].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE),"compute ordinal");
    ze_command_queue_desc_t desc{};
    desc.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    desc.mode=ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    desc.flags=ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ze_command_list_handle_t list{};
    ZE(zeCommandListCreateImmediate(ctx,device,&desc,&list));
    ze_module_desc_t md{};
    md.stype=ZE_STRUCTURE_TYPE_MODULE_DESC;
    md.format=ZE_MODULE_FORMAT_IL_SPIRV;
    md.inputSize=image.size();
    md.pInputModule=image.data();
    ze_module_handle_t module{};
    ZE(zeModuleCreate(ctx,device,&md,&module,nullptr));
    static_assert(sizeof(ze_group_count_t)==3*sizeof(uint32_t));
    auto make=[&](const char* key,unsigned threads) {
        ze_kernel_desc_t kd{};
        kd.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName=key;
        ze_kernel_handle_t k{};
        ZE(zeKernelCreate(module,&kd,&k));
        ZE(zeKernelSetGroupSize(k,threads,1,1));
        return k;
    };
    auto plan_kernel=make("prefill_plan",1);
    auto work=make("prefill_active",256);
    constexpr int length=8192, trials=128, guard=128;
    auto *plan=sycl::malloc_device<uint32_t>(32,q);
    auto *masks=sycl::malloc_device<uint32_t>(trials,q);
    auto *grid=sycl::malloc_host<ze_group_count_t>(1,q);
    auto *gu=sycl::malloc_device<float>(2*length,q);
    auto *out=sycl::malloc_device<sycl::half>(trials*length+guard,q);
    check(plan && masks && grid && gu && out,"allocation");
    ZE(zeKernelSetArgumentValue(plan_kernel,0,sizeof(masks),&masks));
    ZE(zeKernelSetArgumentValue(plan_kernel,1,sizeof(plan),&plan));
    ZE(zeKernelSetArgumentValue(work,0,sizeof(gu),&gu));
    ZE(zeKernelSetArgumentValue(work,1,sizeof(out),&out));
    ZE(zeKernelSetArgumentValue(work,2,sizeof(plan),&plan));
    std::vector<float> input(2*length);
    for(int i=0;i<2*length;++i) input[i]=float((73*i+i/13)%509-254)/128;
    q.memcpy(gu,input.data(),input.size()*sizeof(float)).wait_and_throw();
    const ze_group_count_t one{1,1,1},full{32,1,1};
    for(int active:{1,4,16}) {
        std::vector<uint32_t> pattern(trials);
        for(int step=0;step<trials;++step) {
            int nr=step%8==0 ? 0 : step%8==1 ? 16 : active;
            for(int i=0;i<nr;++i) pattern[step]|=1u<<((5*i+3*step)%16);
        }
        q.memcpy(masks,pattern.data(),trials*4).wait_and_throw();
        std::vector<uint16_t> ref(trials*length+guard),got(ref.size());
        auto batch=[&](int arm,bool timed) {
            q.memset(plan,0,32*4).wait_and_throw();
            q.memset(out,255,got.size()*2).wait_and_throw();
            auto start=Clock::now();
            Clock::duration mid{},tail{};
            for(int step=0;step<trials;++step) {
                ZE(zeCommandListAppendLaunchKernel(list,plan_kernel,&one,nullptr,0,nullptr));
                ZE(zeCommandListAppendBarrier(list,nullptr,0,nullptr));
                if(arm==0) {
                    ZE(zeCommandListAppendMemoryCopy(list,grid,plan,sizeof(*grid),nullptr,0,nullptr));
                    auto t=Clock::now();
                    ZE(zeCommandListHostSynchronize(list,10'000'000'000ull));
                    mid+=Clock::now()-t;
                    check(grid->groupCountX>=1 && grid->groupCountX<=32 &&
                          grid->groupCountY==1 && grid->groupCountZ==1,"grid");
                    ZE(zeCommandListAppendLaunchKernel(list,work,grid,nullptr,0,nullptr));
                } else if(arm==1) {
                    ZE(zeCommandListAppendLaunchKernelIndirect(list,work,
                        reinterpret_cast<const ze_group_count_t*>(plan),nullptr,0,nullptr));
                } else ZE(zeCommandListAppendLaunchKernel(list,work,&full,nullptr,0,nullptr));
                auto t=Clock::now();
                ZE(zeCommandListHostSynchronize(list,10'000'000'000ull));
                tail+=Clock::now()-t;
            }
            auto elapsed=Clock::now()-start;
            q.memcpy(got.data(),out,got.size()*2).wait_and_throw();
            uint32_t state[32];
            q.memcpy(state,plan,sizeof(state)).wait_and_throw();
            check(state[3]==trials && state[5]==trials-1,"round count");
            for(int j=22;j<32;++j) check(!state[j],"plan overrun");
            for(int step=0;step<trials;++step) for(int i=0;i<length;++i) {
                auto bits=got[step*length+i];
                if(!(pattern[step] & (1u<<(i/512)))) check(bits==0xffff,"inactive");
                else {
                    sycl::half h;
                    std::memcpy(&h,&bits,2);
                    double g=input[i*2],u=input[i*2+1];
                    check(std::abs(double(float(h))-g/(1+std::exp(-g))*u)<0.003,"reference");
                }
            }
            for(int i=0;i<guard;++i) check(got[trials*length+i]==0xffff,"output overrun");
            if(arm==0 && !timed) ref=got;
            check(ref==got,"output parity");
            if(timed) {
                check(elapsed>=std::chrono::milliseconds(1),"short batch");
                auto us=[](Clock::duration t){return std::chrono::duration<double,std::micro>(t).count()/trials;};
                std::printf("time %d %d %.5f %.5f %.5f\n",active,arm,us(mid),us(tail),us(elapsed));
            }
        };
        for(int arm:{0,1,2}) batch(arm,false);
        std::printf("route PASS %d\n",active);
        if(order>=0) for(int arm:{0,1,2,2,1,0,0,1,2,2,1,0}) batch(order?2-arm:arm,true);
    }
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(work));
    ZE(zeKernelDestroy(plan_kernel));
    ZE(zeModuleDestroy(module));
    sycl::free(out,q);
    sycl::free(gu,q);
    sycl::free(grid,q);
    sycl::free(masks,q);
    sycl::free(plan,q);
    std::puts("PASS");
}
