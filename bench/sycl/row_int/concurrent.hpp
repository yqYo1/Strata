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
    Pool() {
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
    };
    std::vector<Frame> frames;
    void sweep(std::span<const uint8_t> file,std::span<const float> s,int order) {
        using Clock=std::chrono::steady_clock;
        signs=s;
        out=concurrent_host();
        check(frames.size()==480);
        for(int sample=0;sample<12;++sample) {
            int m=std::min(sample%8,7-sample%8);
            mode=order?3-m:m;
            remaining=480;
            start.arrive_and_wait();
            for(int frame=0;frame<480;++frame) {
                auto& f=frames[frame];
                int l=f.layer,batch=f.batch;
                layer=l;
                x=f.input.data();
                auto ids=f.ids;
                auto res=f.res;
                select_frame(frame);
                std::fill_n(out,64*2048,-12345.f);
                concurrent_setup(batch);
                auto begin=Clock::now();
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
                auto elapsed=Clock::now()-begin;
                if(sample>=4) totals[mode][order*2+(sample-4)/4]+=std::chrono::duration<double,std::milli>(elapsed).count();
                for(int i=0;i<8*batch;++i) if(res[ids[i]]<0)
                    check(!std::memcmp(out+2048*i,f.exact.data()+2048*i,2048*sizeof(float)));
                concurrent_validate(batch,f.gpu.data(),f.expected.data());
            }
        }
    }
};
