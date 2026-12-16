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
    ze_kernel_desc_t kd{};
    kd.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName="prefill_activate";
    ze_kernel_handle_t native{},wrapped{};
    ZE(zeKernelCreate(module,&kd,&native));
    ZE(zeKernelCreate(module,&kd,&wrapped));
    ZE(zeKernelSetGroupSize(native,256,1,1));
    constexpr int experts=16, size=experts*7*512, padded=size+128;
    std::vector<float> input(2*size);
    for(int i=0;i<2*size;i++) input[i]=float((i*73+i/101)%509-254)/128;
    float *gu=sycl::malloc_device<float>(input.size(),q);
    auto *out=sycl::malloc_device<sycl::half>(padded,q);
    check(gu && out,"allocation");
    q.memcpy(gu,input.data(),input.size()*sizeof(float)).wait_and_throw();
    {
        auto bundle=sycl::make_kernel_bundle<backend,sycl::bundle_state::executable>({module,keep},context);
        auto kernel=sycl::make_kernel<backend>({bundle,wrapped,keep},context);
        for(int rows:{1,4,7}) {
            const int count=rows*512;
            const ze_group_count_t grid{uint32_t(count/256),1,1};
            const sycl::nd_range<1> range{sycl::range<1>(count),sycl::range<1>(256)};
            std::vector<sycl::half> ref(padded),got(padded);
            auto queue_desc=desc;
            queue_desc.flags=0;
            ze_command_queue_handle_t queue{};
            ZE(zeCommandQueueCreate(ctx,device,&queue_desc,&queue));
            ze_command_list_desc_t ld{};
            ld.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
            ld.flags=ZE_COMMAND_LIST_FLAG_IN_ORDER;
            ze_command_list_handle_t recorded{},fresh{};
            ZE(zeCommandListCreate(ctx,device,&ld,&recorded));
            ZE(zeCommandListCreate(ctx,device,&ld,&fresh));
            auto append=[&](ze_command_list_handle_t target) {
                for(int i=0;i<experts;++i) {
                    auto *x=gu+2*i*count;
                    auto *y=out+i*count;
                    ZE(zeKernelSetArgumentValue(native,0,sizeof(x),&x));
                    ZE(zeKernelSetArgumentValue(native,1,sizeof(y),&y));
                    ZE(zeCommandListAppendLaunchKernel(target,native,&grid,nullptr,0,nullptr));
                }
            };
            const auto capture=Clock::now();
            append(recorded);
            ZE(zeCommandListClose(recorded));
            std::printf("record_us %d %.4f\n",rows,
                        std::chrono::duration<double,std::micro>(Clock::now()-capture).count());
            auto batch=[&](int arm,int repeat,bool timed) {
                q.memset(out,255,padded*2).wait_and_throw();
                Clock::duration submit{},wait{};
                auto begin=Clock::now();
                for(int r=0;r<repeat;++r) {
                    auto start=Clock::now();
                    if(arm==5) {
                        const ze_group_count_t all{experts*grid.groupCountX,1,1};
                        ZE(zeKernelSetArgumentValue(native,0,sizeof(gu),&gu));
                        ZE(zeKernelSetArgumentValue(native,1,sizeof(out),&out));
                        ZE(zeCommandListAppendLaunchKernel(list,native,&all,nullptr,0,nullptr));
                    } else if(arm==4) {
                        q.submit([&](sycl::handler &h) {
                            h.set_args(gu,out);
                            h.parallel_for(sycl::nd_range<1>{sycl::range<1>(experts*count),
                                                            sycl::range<1>(256)},kernel);
                        });
                    } else if(arm==0) {
                        for(int i=0;i<experts;++i) {
                            auto *x=gu+2*i*count;
                            auto *y=out+i*count;
                            q.submit([&](sycl::handler &h) {
                                h.set_args(x,y);
                                h.parallel_for(range,kernel);
                            });
                        }
                    } else if(arm==1) append(list);
                    else {
                        if(arm==2) {
                            ZE(zeCommandListReset(fresh));
                            append(fresh);
                            ZE(zeCommandListClose(fresh));
                        }
                        auto selected=arm==2 ? fresh : recorded;
                        ZE(zeCommandQueueExecuteCommandLists(queue,1,&selected,nullptr));
                    }
                    auto submitted=Clock::now();
                    if(arm==0 || arm==4) q.wait_and_throw();
                    else if(arm==1 || arm==5) ZE(zeCommandListHostSynchronize(list,10'000'000'000ull));
                    else ZE(zeCommandQueueSynchronize(queue,10'000'000'000ull));
                    submit+=submitted-start;
                    wait+=Clock::now()-submitted;
                }
                auto end=Clock::now();
                q.memcpy(got.data(),out,padded*2).wait_and_throw();
                for(int i=0;i<experts*count;++i) {
                    double g=input[2*i],u=input[2*i+1];
                    check(std::abs(double(float(got[i]))-g/(1+std::exp(-g))*u)<0.003,"reference");
                }
                for(int i=experts*count;i<padded;++i) {
                    uint16_t bits;
                    std::memcpy(&bits,&got[i],2);
                    check(bits==0xffff,"overrun");
                }
                if(arm==0 && !timed) ref=got;
                check(std::memcmp(got.data(),ref.data(),padded*2)==0,"output bits");
                if(timed) {
                    check(end-begin>=std::chrono::milliseconds(1),"short batch");
                    double scale=1e6/(experts*repeat);
                    std::printf("time %d %d %.5f %.5f %.5f\n",rows,arm,
                        std::chrono::duration<double>(submit).count()*scale,
                        std::chrono::duration<double>(wait).count()*scale,
                        std::chrono::duration<double>(end-begin).count()*scale);
                }
            };
            for(int sign:{1,-1}) {
                for(auto &v:input) v*=sign;
                q.memcpy(gu,input.data(),input.size()*sizeof(float)).wait_and_throw();
                for(int arm:{0,1,2,3,4,5}) batch(arm,2,false);
            }
            if(order<0) {
                // Profile separately from all clean batches.
                sycl::queue profile(context,q.get_device(),
                    {sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
                ze_device_properties_t d{};
                d.stype=ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
                ZE(zeDeviceGetProperties(device,&d));
                check(d.timerResolution && d.kernelTimestampValidBits && d.kernelTimestampValidBits<=64,"clock");
                ze_event_pool_desc_t pd{};
                pd.stype=ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
                pd.flags=ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
                pd.count=1;
                ze_event_pool_handle_t pool{};
                ZE(zeEventPoolCreate(ctx,&pd,1,&device,&pool));
                ze_event_desc_t ed{};
                ed.stype=ZE_STRUCTURE_TYPE_EVENT_DESC;
                ed.signal=ZE_EVENT_SCOPE_FLAG_HOST;
                ze_event_handle_t event{};
                ZE(zeEventCreate(pool,&ed,&event));
                ZE(zeKernelSetArgumentValue(native,0,sizeof(gu),&gu));
                ZE(zeKernelSetArgumentValue(native,1,sizeof(out),&out));
                for(int i=0;i<5;++i) {
                    auto ev=profile.submit([&](sycl::handler &h) {
                        h.set_args(gu,out);
                        h.parallel_for(range,kernel);
                    });
                    ev.wait_and_throw();
                    const auto a=ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    const auto b=ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    ZE(zeCommandListAppendLaunchKernel(list,native,&grid,event,0,nullptr));
                    ZE(zeCommandListHostSynchronize(list,10'000'000'000ull));
                    ze_kernel_timestamp_result_t t{};
                    ZE(zeEventQueryKernelTimestamp(event,&t));
                    const auto ticks=(t.global.kernelEnd-t.global.kernelStart) &
                                     (UINT64_MAX >> (64-d.kernelTimestampValidBits));
                    check(b>a && ticks,"timestamp");
                    std::printf("device_ns %d %.1f %.1f\n",rows,double(b-a),ticks*1e9/d.timerResolution);
                    ZE(zeEventHostReset(event));
                }
                ZE(zeEventDestroy(event));
                ZE(zeEventPoolDestroy(pool));
            }
            if(order>=0) for(int arm:{0,1,4,5,5,4,1,0,0,1,4,5,5,4,1,0}) {
                const int mirror=5-arm;
                batch(order ? mirror : arm,128,true);
            }
            ZE(zeCommandListDestroy(recorded));
            ZE(zeCommandListDestroy(fresh));
            ZE(zeCommandQueueDestroy(queue));
        }
    }
    q.wait_and_throw();
    ZE(zeCommandListDestroy(list));
    ZE(zeKernelDestroy(wrapped));
    ZE(zeKernelDestroy(native));
    ZE(zeModuleDestroy(module));
    sycl::free(out,q);
    sycl::free(gu,q);
    std::puts("PASS");
}
