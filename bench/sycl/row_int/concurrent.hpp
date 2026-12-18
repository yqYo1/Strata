#include <atomic>
#include <barrier>
#include <pthread.h>
#include <thread>
#include <chrono>

void concurrent_setup(int);
void retain_frame(int,int,int,int,const uint8_t* const*,const int*,const int*,const int*,
                  const float*,const float*,const float*,const uint8_t*);
void select_frame(int);
void concurrent_submit(int,int);
float* concurrent_host();
void concurrent_finish(int);
void concurrent_validate(int,const float*,const float*);

#ifdef ROW_NATIVE
#include "native_service.hpp"
#endif

struct Pool {
    struct Gate {
        alignas(64) std::atomic<unsigned> arrived{0};
        alignas(64) std::atomic<unsigned> epoch{0};
        void wait() {
            auto before=epoch.load(std::memory_order_relaxed);
            if(arrived.fetch_add(1,std::memory_order_acq_rel)==5) {
                arrived.store(0,std::memory_order_relaxed);
                epoch.store(before+1,std::memory_order_release);
            } else while(epoch.load(std::memory_order_acquire)==before) _mm_pause();
        }
    } spin,entry;
    std::barrier<> launch{6};
    int remaining=0;
    void release_jobs() {
        if(mode&2) entry.wait();
        else launch.arrive_and_wait();
    }
    std::barrier<> end{6};
    std::barrier<> start{6};
    std::thread workers[5];
    std::atomic<int> cursor;
    struct Task {
        std::span<const uint8_t> record;
        int slot[2],count;
    } tasks[64];
    int layer,length,mode;
    const float* x;
    float* out;
    std::span<const float> signs;
    std::atomic<bool> stop{false};
    double totals[4][4]{};
    static void pin(int id) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(id,&set);
        check(!pthread_setaffinity_np(pthread_self(),sizeof(set),&set));
    }
    void drain() {
        decode::Workspace work;
        constexpr int n=2048;
        for(;;) {
            int i=cursor.fetch_add(1,std::memory_order_relaxed);
            if(i>=length) break;
            auto& job=tasks[i];
            if(job.count==1) {
                int j=job.slot[0];
                decode::expert<1>(job.record,layer,signs,{x+j/8*n,n},{out+j*n,n},work);
            } else {
                std::array<float,2*n> input,output;
                for(int r=0;r<2;++r)
                    std::memcpy(input.data()+r*n,x+job.slot[r]/8*n,n*sizeof(float));
                decode::Input<2> prepared;
                decode::prepare(prepared,layer,signs,input,work);
                decode::prepared_expert(job.record,layer,signs,prepared,output,work);
                for(int r=0;r<2;++r)
                    std::memcpy(out+job.slot[r]*n,output.data()+r*n,n*sizeof(float));
            }
        }
        if(!(mode&1)) end.arrive_and_wait();
        else spin.wait();
    }
    bool shutdown=false;
    cpu_set_t allowed;
    Pool() {
        check(!pthread_getaffinity_np(pthread_self(),sizeof(allowed),&allowed));
        for(int i=0;i<5;++i) workers[i]=std::thread([this,i] {
            pin(i+1);
            for(;;) {
                start.arrive_and_wait();
                if(shutdown) return;
                for(int j=0;j<480;++j) {
                    release_jobs();
                    if(stop) return;
                    drain();
                }
            }
        });
        pin(0);
    }
    ~Pool() {
        stop=true;
        if(remaining) release_jobs();
        else { shutdown=true; start.arrive_and_wait(); }
        for(auto& w:workers) w.join();
    }
    struct Frame {
        int layer,batch,ids[64],res[256];
        std::vector<float> input,exact,gpu,expected;
#ifdef ROW_NATIVE
        std::vector<float> weights,shared,host0,gpu0,ref0;
#endif
    };
    std::vector<Frame> frames;
#ifdef ROW_NATIVE
    std::vector<NativeLayer> layers;
    void prepare_native(fs::path root) {
        layers=native_weights(root,frames);
        for(int i=0;i<480;++i) {
            auto& f=frames[i];
            auto& l=layers[f.layer];
            const uint8_t* records[64];
            int groups=0,hits=0;
            for(int e=0;e<256;++e) if(f.res[e]>=0) {
                int n=std::count(f.ids,f.ids+8*f.batch,e);
                if(n) records[groups++]=l.data[e].data();
                hits+=n;
            }
            select_frame(i);
            native_upload(i,l.fmt.gu_type,l.fmt.d_type,groups,l.fmt.bytes,records,hits,f.batch);
            f.host0.assign(f.batch*8*width,-12345.f);
            f.gpu0.resize(64*width);
            f.ref0=f.shared;
            native_frame(l,f,f.host0.data(),nullptr);
            concurrent_setup(f.batch);
            native_submit(i,f.batch);
            native_read(f.gpu0.data());
            for(int j=0;j<64;++j) {
                bool hit=j<8*f.batch && f.res[f.ids[j]]>=0;
                for(int k=0;k<width;++k) {
                    int idx=j*width+k;
                    float v=f.gpu0[idx];
                    check(std::isfinite(v) && ((v!=-12345.f)==hit));
                    if(j>=f.batch*8) continue;
                    check((f.host0[idx]==-12345.f)==hit);
                    if(!hit) v=f.host0[idx];
                    auto& sum=f.ref0[(j/8)*width+k];
                    sum=j%8 ? std::fma(v,f.weights[j],sum) : v*f.weights[j];
                    if(j%8==7) sum+=f.shared[(j/8)*width+k];
                    check(std::isfinite(sum));
                }
            }
        }
    }
#endif
    void sweep(std::span<const uint8_t> file,std::span<const float> s,int order) {
        using Clock=std::chrono::steady_clock;
        signs=s;
        out=concurrent_host();
        check(frames.size()==480);
        for(int sample=0;sample<12;++sample) {
            int m=std::min(sample%8,7-sample%8);
            int arm=order?3-m:m;
            mode=arm;
#ifdef ROW_NATIVE
            std::unique_ptr<native::ExpertPool> g25;
            if(arm<2) {
                check(!pthread_setaffinity_np(pthread_self(),sizeof(allowed),&allowed));
                g25=std::make_unique<native::ExpertPool>(5,true,true);
                auto cpus=g25->worker_cores();
                check(g25->host_works() && g25->workers()==5 && cpus.size()>=5);
                std::sort(cpus.begin(),cpus.begin()+5);
                for(int i=0;i<5;++i) check(cpus[i]==i+1);
                pin(0);
            }
            if(arm==2) mode=1;
            reset_results();
            auto wall=Clock::now();
            double cpu=process_ms();
            if(arm>=2)
#endif
            {
                remaining=480;
                start.arrive_and_wait();
            }
            for(int frame=0;frame<480;++frame) {
                auto& f=frames[frame];
                int l=f.layer,batch=f.batch;
                layer=l;
                x=f.input.data();
                auto ids=f.ids;
                auto res=f.res;
                select_frame(frame);
#ifndef ROW_NATIVE
                std::fill_n(out,64*2048,-12345.f);
                concurrent_setup(batch);
                auto begin=Clock::now();
#else
                out=select_results(frame);
                if(arm<2) {
                    native_submit(frame,batch,arm==1);
                    native_frame(layers[l],f,out,g25.get());
                    native_finish(frame,batch);
                } else
#endif
                {
                    uint64_t used=0;
                    length=0;
                    for(int i=0;i<8*batch;++i) {
                        if(res[ids[i]]>=0 || ((used>>i)&1)) continue;
                        auto& job=tasks[length++];
                        job.record=Layout::expert(file,l,ids[i]);
                        job.slot[0]=i;
                        job.count=1;
                        for(int j=i+1;j<8*batch;++j) if(ids[j]==ids[i]) {
                            job.slot[1]=j;
                            job.count=2;
                            used|=uint64_t(1)<<j;
                            break;
                        }
                    }
                    cursor.store(0,std::memory_order_relaxed);
                    release_jobs();
                    --remaining;
                    try { concurrent_submit(l,batch); }
                    catch(...) { drain(); throw; }
                    drain();
                    concurrent_finish(batch);
                }
#ifdef ROW_NATIVE
            }
            auto elapsed=Clock::now()-wall;
            cpu=process_ms()-cpu;
            if(sample>=4) {
                double ms=std::chrono::duration<double,std::milli>(elapsed).count();
                totals[arm][order*2+(sample-4)/4]+=ms;
                std::printf("cost %d %.5f %.5f\n",arm,cpu,ms);
            }
            g25.reset();
            for(int frame=0;frame<480;++frame) {
                auto& f=frames[frame];
                int batch=f.batch;
                auto ids=f.ids;
                auto res=f.res;
                out=select_results(frame);
                if(arm<2) {
                    for(int i=0;i<8*batch;++i) if(res[ids[i]]<0)
                        check(!std::memcmp(out+2048*i,f.host0.data()+2048*i,2048*sizeof(float)));
                    concurrent_validate(batch,f.gpu0.data(),f.ref0.data());
                    continue;
                }
#else
                auto elapsed=Clock::now()-begin;
                if(sample>=4) totals[mode][order*2+(sample-4)/4]+=std::chrono::duration<double,std::milli>(elapsed).count();
#endif
                for(int i=0;i<8*batch;++i) if(res[ids[i]]<0)
                    check(!std::memcmp(out+2048*i,f.exact.data()+2048*i,2048*sizeof(float)));
                concurrent_validate(batch,f.gpu.data(),f.expected.data());
            }
        }
    }
};
