// Main-authored CPU calibration. Production math is linked, never copied.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <latch>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sched.h>
#include <span>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;
constexpr int group = 6, reps = 5;
constexpr size_t guard = 64;
constexpr uint64_t contention_passes = 80;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }
double cpu_seconds(int who = RUSAGE_SELF) {
    rusage r{}; require(getrusage(who, &r)==0, "getrusage");
    return r.ru_utime.tv_sec+r.ru_utime.tv_usec*1e-6+r.ru_stime.tv_sec+r.ru_stime.tv_usec*1e-6;
}
struct Buffer {
    uint8_t* base = nullptr; size_t bytes;
    bool owns_storage;
    explicit Buffer(size_t n, uint8_t* storage = nullptr) : bytes(n), owns_storage(storage == nullptr) {
        require(n <= std::numeric_limits<size_t>::max() - 3 * guard, "allocation extent");
        const size_t aligned = ((n + 3 * guard - 1) / guard) * guard;
        base = owns_storage ? static_cast<uint8_t*>(std::aligned_alloc(guard, aligned)) : storage;
        require(base != nullptr, "allocation");
        std::memset(base, 0xA7, n+2*guard);
    }
    ~Buffer() { if (owns_storage) std::free(base); }
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    uint8_t* data() const { return base+guard; }
    void check() const {
        for (size_t i=0;i<guard;++i) require(base[i]==0xA7 && base[guard+bytes+i]==0xA7, "buffer canary");
    }
};
void pin(int core) {
    cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(core,&mask);
    require(sched_setaffinity(0,sizeof mask,&mask)==0, "CPU affinity");
}
void pread_exact(int fd, uint8_t* dest, size_t n, uint64_t off) {
    struct stat st{}; require(fstat(fd,&st)==0, "model stat");
    require(off<=static_cast<uint64_t>(st.st_size) && n<=static_cast<uint64_t>(st.st_size)-off, "model slice bounds");
    while (n) { const auto k=pread(fd,dest,n,static_cast<off_t>(off));
        require(k>0,"model slice read"); dest+=k; off+=k; n-=k; }
}
struct Inputs {
    cpu::NativeFmt fmt;
    std::vector<std::unique_ptr<Buffer>> blobs, outputs;
    std::array<std::unique_ptr<Buffer>,4> acts;
    std::array<std::array<float,cpu::H>,4> x;
    std::vector<cpu::ExpertJobMulti> jobs;
    int count;
    Inputs(const char* path, int gu, int dn, uint64_t go, uint64_t uo, uint64_t dno, size_t blob_bytes) {
        std::string err; require(cpu::native_fmt(gu,dn,cpu::H,cpu::FF,fmt,err),err.c_str());
        require(fmt.bytes==blob_bytes && fmt.gu_type!=42, "unsupported fixture geometry");
        count=group*static_cast<int>((((96ull<<20)+fmt.bytes-1)/fmt.bytes+group-1)/group);
        require(count<=96 && count*fmt.bytes>=96ull<<20, "stream extent");
        const int fd=open(path,O_RDONLY|O_CLOEXEC); require(fd>=0,"open model shard");
        for (int e=0;e<count;++e) {
            auto b=std::make_unique<Buffer>(fmt.bytes);
            pread_exact(fd,b->data(),fmt.up_off,go+e*fmt.up_off);
            pread_exact(fd,b->data()+fmt.up_off,fmt.up_off,uo+e*fmt.up_off);
            const auto down_bytes=fmt.bytes-fmt.down_off;
            pread_exact(fd,b->data()+fmt.down_off,down_bytes,dno+e*down_bytes);
            blobs.push_back(std::move(b)); outputs.push_back(std::make_unique<Buffer>(4*cpu::H*sizeof(float)));
        }
        close(fd);
        // A reproducible finite activation; token t retains its input at every NT.
        uint32_t state=20261020;
        for (int t=0;t<4;++t) {
            for (auto& value:x[t]) { state=1664525u*state+1013904223u; value=(int(state>>8)-8388608)*0x1p-23f; }
            acts[t]=std::make_unique<Buffer>(fmt.act_bytes);
        }
        jobs.resize(count);
        for (int e=0;e<count;++e) {
            jobs[e].blob=blobs[e]->data();
            for (int t=0;t<4;++t) {
                jobs[e].nact[t]=acts[t]->data();
                jobs[e].out[t]=reinterpret_cast<float*>(outputs[e]->data())+t*cpu::H;
            }
        }
    }
    void quant(int nt) { for (int t=0;t<nt;++t) cpu::native_quant_act(fmt,x[t].data(),acts[t]->data()); }
    void check(int n, int nt) {
        for (auto& b:blobs) b->check();
        for (auto& b:acts) b->check();
        for (int e=0;e<n;++e) {
            outputs[e]->check();
            for (int t=0;t<nt;++t) for (int r=0;r<cpu::H;++r)
                require(std::isfinite(jobs[e].out[t][r]),"nonfinite result");
        }
    }
    // Outside timing: check GU and Down separately against ggml's same-input
    // vec_dot, then the complete production pool against the serial same route.
    std::array<double,4> validate(cpu::ExpertPool& pool, int nt) {
        quant(nt); for (auto& j:jobs) j.nt=nt;
        pool.run_split_multi_native(fmt,jobs.data(),group);
        double gu_error=0,down_error=0,pool_error=0,q2_ggml_gap=0;
        for (int e=0;e<group;++e) {
            Buffer ff(4*cpu::FF*sizeof(float)), out(4*cpu::H*sizeof(float));
            std::array<std::unique_ptr<Buffer>,4> hq;
            std::array<cpu::ActQ,4> a2{};
            const void* ap[4]; const void* hp[4]; const cpu::ActQ* a2p[4]; float* fp[4]; float* op[4];
            for (int t=0;t<nt;++t) {
                ap[t]=acts[t]->data(); fp[t]=reinterpret_cast<float*>(ff.data())+t*cpu::FF;
                op[t]=reinterpret_cast<float*>(out.data())+t*cpu::H;
                hq[t]=std::make_unique<Buffer>(fmt.h_bytes); hp[t]=hq[t]->data(); a2p[t]=&a2[t];
            }
            cpu::native_gu_rows(fmt,blobs[e]->data(),ap,nt,fp,0,cpu::FF);
            double gn=0,gd=0;
            const auto dotg=ggml_get_type_traits_cpu(static_cast<ggml_type>(fmt.gu_type))->vec_dot;
            for (int t=0;t<nt;++t) for (int r=0;r<cpu::FF;++r) {
                float g=0,u=0;
                dotg(cpu::H,&g,0,blobs[e]->data()+r*fmt.gu_row,0,ap[t],0,1);
                dotg(cpu::H,&u,0,blobs[e]->data()+fmt.up_off+r*fmt.gu_row,0,ap[t],0,1);
                float want=(g/(1.f+std::exp(-g)))*u;
                require(std::isfinite(want),"nonfinite reference");
                gn+=std::abs(double(fp[t][r])-want); gd+=std::abs(double(want));
            }
            gu_error=std::max(gu_error,gn/(gd+1e-30));
            for (int t=0;t<nt;++t) {
                cpu::native_quant_h(fmt,fp[t],hq[t]->data());
                if (fmt.d_type==42) cpu::act_quant_any(fp[t],cpu::FF,a2[t]);
            }
            if (fmt.d_type==42) cpu::q2_rows_any(blobs[e]->data()+fmt.down_off,fmt.d_row,cpu::FF/64,a2p,nt,op,0,cpu::H);
            else cpu::native_down_rows(fmt,blobs[e]->data(),hp,nt,op,0,cpu::H);
            const auto dotd=ggml_get_type_traits_cpu(static_cast<ggml_type>(fmt.d_type))->vec_dot;
            double dn=0,dd=0,pn=0,pd=0,ggn=0,ggd=0;
            for (int t=0;t<nt;++t) for (int r=0;r<cpu::H;++r) {
                float want=0; dotd(cpu::FF,&want,0,blobs[e]->data()+fmt.down_off+r*fmt.d_row,0,hp[t],0,1);
                require(std::isfinite(want) && std::isfinite(op[t][r]),"nonfinite Down reference");
                double same_contract=want;
                if(fmt.d_type==42) {
                    // Q2_0's production ActQ retains FLOAT scales. GGML Q8_0
                    // stores HALF scales, so it is a different quantization
                    // contract. Independent scalar dot, same ActQ codes/scales;
                    // no vector unpack/reduction or production dot is reused.
                    same_contract=0;
                    const uint8_t* row=blobs[e]->data()+fmt.down_off+r*fmt.d_row;
                    for(int b=0;b<cpu::FF/64;++b) {
                        ggml_fp16_t wh;std::memcpy(&wh,row+b*18,2);
                        const double scale=ggml_fp16_to_fp32(wh);
                        for(int half=0;half<2;++half) {
                            int sum=0;
                            for(int j=0;j<32;++j) {
                                const int i=half*32+j;
                                const int code=((row[b*18+2+i/4]>>(2*(i%4)))&3)-1;
                                sum+=code*int(a2[t].q[b*64+i]);
                            }
                            same_contract+=scale*double(a2[t].scale[2*b+half])*sum;
                        }
                    }
                    ggn+=std::abs(double(op[t][r])-want);ggd+=std::abs(double(want));
                }
                dn+=std::abs(double(op[t][r])-same_contract); dd+=std::abs(same_contract);
                pn+=std::abs(double(jobs[e].out[t][r])-op[t][r]); pd+=std::abs(double(op[t][r]));
            }
            down_error=std::max(down_error,dn/(dd+1e-30)); pool_error=std::max(pool_error,pn/(pd+1e-30));
            q2_ggml_gap=std::max(q2_ggml_gap,ggn/(ggd+1e-30));
            ff.check(); out.check(); for(int t=0;t<nt;++t) hq[t]->check();
        }
        check(group,nt);
        if(!(gu_error<=1e-5 && down_error<=1e-5 && pool_error==0))
            std::cerr<<"GU="<<gu_error<<" Down="<<down_error<<" pool="<<pool_error<<" Q2/GGML-scale-gap="<<q2_ggml_gap<<std::endl;
        require(gu_error<=1e-5 && down_error<=1e-5 && pool_error==0, "numerical calibration gate");
        return {gu_error,down_error,pool_error,q2_ggml_gap};
    }
};
struct PublicationTiming {
    Clock::duration prefix{}, tail{};
    uint64_t calls = 0;
};

template<class F> void measure(F pass, uint64_t bytes, uint64_t visits, const std::string& fields,
                              cpu::ExpertPool* pool = nullptr, bool audit_host = false,
                              const PublicationTiming* publication = nullptr,
                              uint64_t fixed_passes = 0) {
    pass();
    double fastest=1e9;
    for(int i=0;i<5;++i) { const auto t=Clock::now(); pass(); fastest=std::min(fastest,seconds(t)); }
    const auto timer_start=Clock::now();
    for(int i=0;i<10000;++i) { const auto t=Clock::now(); (void)t; }
    const double timer_s=seconds(timer_start)/10000;
    const int queries = publication ? 6 : 1; // Three clocks for each of the two layer batches.
    require(fastest>0 && queries*timer_s/fastest<.001,"per-pass timer overhead exceeds0.1%");
    std::cout<<"{\"kind\":\"timer_check\","<<fields<<",\"query_s\":"<<timer_s<<",\"fastest_pass_s\":"<<fastest<<"}"<<std::endl;
    // Integer complete passes, fixed minimum time. An unusually slow pilot
    // cannot select an undersized batch. Preserve the original >=1s gate.
    for(int r=0;r<reps;++r) {
        const double gu=pool?pool->ms_multi_gu:0, q=pool?pool->ms_multi_q:0, down=pool?pool->ms_multi_down:0;
        const auto pool_bytes = pool ? pool->multi_bytes : 0;
        const PublicationTiming prior = publication ? *publication : PublicationTiming{};
        const auto h0 = audit_host ? cpu_seconds(RUSAGE_THREAD) : 0;
        const auto c0=cpu_seconds(); const auto t0=Clock::now();
        uint64_t iterations=0; double elapsed;
        do { pass(); ++iterations; elapsed=seconds(t0); }
        while (fixed_passes ? iterations < fixed_passes : elapsed < 1.3 && iterations < 1000000);
        const double wall=seconds(t0), process_cpu=cpu_seconds()-c0;
        const double host_cpu = audit_host ? cpu_seconds(RUSAGE_THREAD) - h0 : 0;
        require(wall>=1.0 && iterations<1000000,"timing floor/iteration budget");
        if (audit_host && pool)
            require(static_cast<uint64_t>(pool->multi_bytes - pool_bytes) == bytes * iterations,
                    "expert replay byte accounting");
        std::cout<<"{\"kind\":\"sample\","<<fields<<",\"attempt\":0,\"rep\":"<<r
            <<",\"iterations\":"<<iterations<<",\"visits\":"<<visits*iterations
            <<",\"requested_bytes\":"<<bytes*iterations<<",\"wall_s\":"<<wall<<",\"cpu_s\":"<<process_cpu;
        if(pool) std::cout<<",\"gu_s\":"<<(pool->ms_multi_gu-gu)*.001<<",\"q_s\":"<<(pool->ms_multi_q-q)*.001<<",\"down_s\":"<<(pool->ms_multi_down-down)*.001;
        if (audit_host) std::cout << ",\"host_cpu_s\":" << host_cpu;
        if (publication) {
            using Seconds = std::chrono::duration<double>;
            std::cout << ",\"prefix_s\":" << Seconds(publication->prefix - prior.prefix).count()
                      << ",\"tail_s\":" << Seconds(publication->tail - prior.tail).count()
                      << ",\"publications\":" << publication->calls - prior.calls;
        }
        std::cout<<"}"<<std::endl;
    }
}
// Every loaded word contributes to a checksum. No stores to the measured
// buffer; workers persist across timed passes. This is a sequential-read
// reference, not physical DRAM traffic or a low-bit arithmetic upper bound.
__attribute__((noinline)) uint64_t scan(const uint64_t* p, size_t n) {
    __m256i v=_mm256_setzero_si256();
    for(size_t i=0;i<n;i+=4) v=_mm256_add_epi64(v,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i)));
    alignas(32) uint64_t a[4]; _mm256_store_si256(reinterpret_cast<__m256i*>(a),v);
    return a[0]+a[1]+a[2]+a[3];
}

template<class F> void with_replay_contention(std::string_view arm, int core, F pass) {
    if (arm == "quiet") {
        pass();
        std::cout << "{\"kind\":\"contender\",\"arm\":\"quiet\",\"cpu\":-1,\"span_bytes\":0,"
                     "\"passes\":0,\"wall_s\":0,\"thread_cpu_s\":0}" << std::endl;
        return;
    }

    const size_t bytes = arm == "cached" ? 256ull << 10 : 128ull << 20;
    uint64_t scans = 0;
    double wall = 0, thread_cpu = 0;
    std::latch ready(1);
    std::exception_ptr setup_error, run_error;
    std::jthread worker([&](std::stop_token stop) {
        std::vector<uint64_t> data;
        uint64_t expected = 0;
        Clock::time_point start;
        double cpu_start = 0;
        try {
            pin(core);
            require(sched_getcpu() == core, "contender core placement");
            data.resize(bytes / sizeof(uint64_t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] = i * 6364136223846793005ull + 1442695040888963407ull;
                expected += data[i];
            }
            require(scan(data.data(), data.size()) == expected, "initial contender checksum");
            cpu_start = cpu_seconds(RUSAGE_THREAD);
            start = Clock::now();
        } catch (...) {
            setup_error = std::current_exception();
            ready.count_down();
            return;
        }
        ready.count_down();
        try {
            do {
                // Every pass must reload the buffer even though its values stay fixed.
                asm volatile("" ::: "memory");
                require(scan(data.data(), data.size()) == expected, "contender checksum");
                ++scans;
            } while (!stop.stop_requested());
            thread_cpu = cpu_seconds(RUSAGE_THREAD) - cpu_start;
            wall = seconds(start);
            require(sched_getcpu() == core, "contender core changed");
        } catch (...) {
            run_error = std::current_exception();
        }
    });
    ready.wait();
    if (setup_error) std::rethrow_exception(setup_error);
    pass();
    worker.request_stop();
    worker.join();
    if (run_error) std::rethrow_exception(run_error);
    std::cout << "{\"kind\":\"contender\",\"arm\":\"" << arm << "\",\"cpu\":" << core
              << ",\"span_bytes\":" << bytes << ",\"passes\":" << scans
              << ",\"wall_s\":" << wall << ",\"thread_cpu_s\":" << thread_cpu << '}' << std::endl;
}
void verify_placement(int host, std::vector<int> workers) {
    std::vector<int> observed;
    bool found_host = false;
    for (const auto& task : std::filesystem::directory_iterator("/proc/self/task")) {
        const int tid = std::stoi(task.path().filename().string());
        cpu_set_t mask;
        CPU_ZERO(&mask);
        require(sched_getaffinity(tid, sizeof mask, &mask) == 0 && CPU_COUNT(&mask) == 1,
                "replay thread has no single-CPU affinity");
        if (tid == getpid()) {
            require(CPU_ISSET(host, &mask), "replay caller affinity differs");
            found_host = true;
        } else {
            for (int id = 0; id < CPU_SETSIZE; ++id)
                if (CPU_ISSET(id, &mask)) observed.push_back(id);
        }
    }
    std::sort(workers.begin(), workers.end());
    std::sort(observed.begin(), observed.end());
    require(found_host && workers == observed, "replay worker affinity differs");
}

void report_placement(int host, const std::vector<int>& workers, bool caller_computes) {
    std::cout << "{\"kind\":\"replay_placement\",\"host_cpu\":" << host << ",\"workers\":[";
    for (size_t i = 0; i < workers.size(); ++i)
        std::cout << (i ? "," : "") << workers[i];
    std::cout << "],\"caller_computes\":" << (caller_computes ? "true" : "false") << "}" << std::endl;
}

void ram_scan(const std::vector<int>& cores, size_t bytes = 256ull << 20, int caller_core = -1,
              bool timing = true) {
    require(bytes >= 32 && bytes % 32 == 0, "scan layout");
    const bool replay = caller_core >= 0;
    const int host = replay ? caller_core : cores.front();
    const bool caller_reads = host == cores.front();
    const size_t first_worker = caller_reads ? 1 : 0;
    const size_t words = bytes / sizeof(uint64_t);
    std::vector<uint64_t> data(words); uint64_t expected=0;
    for(size_t i=0;i<words;++i) { data[i]=i*6364136223846793005ull+1442695040888963407ull; expected+=data[i]; }
    std::barrier phase(static_cast<ptrdiff_t>(cores.size() + !caller_reads));
    std::atomic<bool> stop{false}; std::vector<uint64_t> sums(cores.size()); std::vector<std::thread> workers;
    auto work=[&](size_t id) {
        pin(cores[id]);
        const size_t b=(words/4*id/cores.size())*4,e=(words/4*(id+1)/cores.size())*4;
        for(;;) { phase.arrive_and_wait(); if(stop.load()) break; sums[id]=scan(data.data()+b,e-b); phase.arrive_and_wait(); }
    };
    for(size_t i=first_worker;i<cores.size();++i) workers.emplace_back(work,i);
    pin(host);
    auto pass=[&] {
        phase.arrive_and_wait(); const size_t end=(words/4/cores.size())*4;
        if (caller_reads) sums[0] = scan(data.data(), end);
        phase.arrive_and_wait();
        require(std::accumulate(sums.begin(),sums.end(),uint64_t(0))==expected,"RAM checksum");
    };
    try {
        const std::vector<int> worker_cores(cores.begin() + first_worker, cores.end());
        if (replay) {
            pass();
            verify_placement(host, worker_cores);
            report_placement(host, worker_cores, caller_reads);
        }
        if (timing)
            measure(pass, bytes, 1, "\"mode\":\"scan\",\"threads\":" + std::to_string(cores.size()),
                    nullptr, replay);
        if (replay) verify_placement(host, worker_cores);
    }
    catch(...) { stop=true; phase.arrive_and_wait(); for(auto& t:workers)t.join(); throw; }
    stop=true; phase.arrive_and_wait(); for(auto& t:workers)t.join();
}

constexpr int replay_rows = 4, replay_experts = 512;

struct ReplayLayer {
    cpu::NativeFmt format;
    std::array<uint64_t, 3> offsets{};
    std::array<std::unique_ptr<Buffer>, replay_experts> weights;
    int fd = -1;

    ~ReplayLayer() { if (fd >= 0) close(fd); }

    void open_source(std::istream& in, bool allow_iq2) {
        int gu = 0, down = 0;
        uint64_t bytes = 0;
        std::string path, error;
        in >> gu >> down >> bytes >> offsets[0] >> offsets[1] >> offsets[2] >> std::quoted(path);
        require(in.good() && (gu == 18 || gu == 21 || (allow_iq2 && gu == 22)) &&
                down == 20 && path.starts_with('/'),
                "replay layer schema");
        require(cpu::native_fmt(gu, down, cpu::H, cpu::FF, format, error), error.c_str());
        require(format.bytes == bytes &&
                std::ranges::all_of(offsets, [&](uint64_t offset) {
                    return offset <= std::numeric_limits<uint64_t>::max() - replay_experts * bytes;
                }), "replay weight layout");
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "open replay model shard");
    }

    const uint8_t* weight(int expert) {
        auto& blob = weights[expert];
        if (!blob) {
            auto slice = std::make_unique<Buffer>(format.bytes);
            const auto gu = format.up_off;
            const auto down = format.bytes - format.down_off;
            pread_exact(fd, slice->data(), gu, offsets[0] + expert * gu);
            pread_exact(fd, slice->data() + gu, gu, offsets[1] + expert * gu);
            pread_exact(fd, slice->data() + format.down_off, down, offsets[2] + expert * down);
            blob = std::move(slice);
        }
        return blob->data();
    }
};

struct ReplayBatch {
    std::array<std::unique_ptr<Buffer>, replay_rows> acts;
    std::vector<std::unique_ptr<Buffer>> outputs;
    std::vector<cpu::ExpertJobMulti> jobs;
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    std::vector<int> first_token;
#endif
    const cpu::NativeFmt* format = nullptr;
    int width = 0;

    void read(std::istream& in, std::span<ReplayLayer> layers) {
        int window = 0, layer_index = 0, count = 0;
        in >> window >> width >> layer_index >> count;
        require(in.good() && window >= 0 && window < 262144 && width >= 1 && width <= replay_rows &&
                layer_index >= 0 && layer_index < static_cast<int>(layers.size()) &&
                count >= 1 && count <= 10 * width, "replay batch geometry");
        auto& layer = layers[layer_index];
        format = &layer.format;
        uint32_t seed = 20261125u ^ (static_cast<uint32_t>(window) * 0x9e3779b9u + layer_index);
        for (int t = 0; t < width; ++t) {
            std::array<float, cpu::H> x;
            for (auto& value : x) {
                seed = 1664525u * seed + 1013904223u;
                value = (int(seed >> 8) - 8388608) * 0x1p-23f;
            }
            acts[t] = std::make_unique<Buffer>(format->act_bytes);
            cpu::native_quant_act(*format, x.data(), acts[t]->data());
        }
        std::array<bool, replay_experts> seen{};
        for (int i = 0; i < count; ++i) {
            int expert = 0;
            cpu::ExpertJobMulti job;
            in >> expert >> job.nt;
            require(in.good() && expert >= 0 && expert < replay_experts && !seen[expert] &&
                    job.nt > 0 && job.nt <= width, "replay job geometry");
            seen[expert] = true;
            job.blob = layer.weight(expert);
            auto out = std::make_unique<Buffer>(job.nt * cpu::H * sizeof(float));
            int previous_row = -1;
            for (int t = 0; t < job.nt; ++t) {
                int row = 0;
                in >> row;
                require(!in.fail() && row > previous_row && row < width, "replay job row order");
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
                if (t == 0) first_token.push_back(row);
#endif
                previous_row = row;
                job.nact[t] = acts[row]->data();
                job.out[t] = reinterpret_cast<float*>(out->data()) + t * cpu::H;
            }
            jobs.push_back(job);
            outputs.push_back(std::move(out));
        }
    }

    // The pool borrows these buffers until its synchronous retirement.
    void run(cpu::ExpertPool& pool, bool by_expert = false) {
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
        if (by_expert) {
            require(pool.run_decode_native_by_expert(*format, jobs.data(), static_cast<int>(jobs.size())),
                    "by-expert schedule refused the replay batch");
            return;
        }
#endif
        (void) by_expert;
        pool.run_split_multi_native(*format, jobs.data(), static_cast<int>(jobs.size()),
                                    cpu::NativeGuPhase::Decode, width);
    }

    void validate(cpu::ExpertPool& pool, bool by_expert = false) {
        for (const auto& job : jobs)
            for (int t = 0; t < job.nt; ++t)
                std::fill_n(job.out[t], cpu::H, std::numeric_limits<float>::quiet_NaN());
        run(pool, by_expert);
        for (const auto& job : jobs) {
            std::array<std::array<float, cpu::FF>, replay_rows> hidden;
            std::array<std::array<float, cpu::H>, replay_rows> expected;
            std::array<std::unique_ptr<Buffer>, replay_rows> quant;
            std::array<float*, replay_rows> hidden_rows{}, expected_rows{};
            std::array<const void*, replay_rows> quant_rows{};
            for (int t = 0; t < job.nt; ++t) {
                hidden_rows[t] = hidden[t].data();
                expected_rows[t] = expected[t].data();
                quant[t] = std::make_unique<Buffer>(format->h_bytes);
                quant_rows[t] = quant[t]->data();
            }
            cpu::native_gu_rows(*format, job.blob, job.nact, job.nt, hidden_rows.data(), 0, cpu::FF);
            for (int t = 0; t < job.nt; ++t)
                cpu::native_quant_h(*format, hidden_rows[t], quant[t]->data());
            cpu::native_down_rows(*format, job.blob, quant_rows.data(), job.nt, expected_rows.data(), 0, cpu::H);
            for (int t = 0; t < job.nt; ++t) {
                quant[t]->check();
                for (int row = 0; row < cpu::H; ++row)
                    require(std::isfinite(expected[t][row]) && job.out[t][row] == expected[t][row],
                            "replay pool differs from serial native output");
                require(std::memcmp(job.out[t], expected[t].data(), cpu::H * sizeof(float)) == 0,
                        "replay pool changes the serialized output bits");
            }
        }
        for (const auto& in : acts) if (in) in->check();
        for (const auto& out : outputs) out->check();
    }

#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    int first_pair_prefix() const {
        const int total = static_cast<int>(jobs.size());
        const int prefix = static_cast<int>(std::count_if(first_token.begin(), first_token.end(),
                                                         [](int token) { return token < 2; }));
        require(width == 4 && first_token.size() == jobs.size() && std::is_sorted(first_token.begin(), first_token.end())
                && 0 < prefix && prefix < total, "exact T4 publication prefix required");
        return prefix;
    }

    void time_publication(cpu::ExpertPool& pool, int prefix, bool caller_helps_prefix, PublicationTiming& stats) {
        Clock::time_point ready;
        const auto publish = +[](void* context) noexcept {
            *static_cast<Clock::time_point*>(context) = Clock::now();
        };
        const cpu::ExpertPool::DecodePublication publication{prefix, publish, &ready, false, caller_helps_prefix};
        const auto start = Clock::now();
        require(pool.run_decode_native_by_expert(*format, jobs.data(), static_cast<int>(jobs.size()), &publication),
                "timed publication refused the replay batch");
        const auto end = Clock::now();
        require(start <= ready && ready <= end, "timed publication order");
        stats.prefix += ready - start;
        stats.tail += end - ready;
        ++stats.calls;
    }

    void validate_publication(cpu::ExpertPool& pool, bool report = true, bool caller_helps_prefix = false) {
        const int total = static_cast<int>(jobs.size());
        const int prefix = first_pair_prefix();
        validate(pool, true);

        std::vector<std::vector<float>> expected;
        for (const auto& job : jobs) {
            auto& values = expected.emplace_back();
            for (int t = 0; t < job.nt; ++t) values.insert(values.end(), job.out[t], job.out[t] + cpu::H);
        }
        struct Readback {
            const std::vector<cpu::ExpertJobMulti>& jobs;
            const std::vector<std::vector<float>>& expected;
            int ready_jobs;
            int calls = 0;
            bool exact = true;

            bool matches(int count) const noexcept {
                for (int j = 0; j < count; ++j)
                    for (int t = 0; t < jobs[j].nt; ++t)
                        if (std::memcmp(jobs[j].out[t], expected[j].data() + t * cpu::H,
                                        cpu::H * sizeof(float)) != 0) return false;
                return true;
            }
        };
        const auto ready = +[](void* opaque) noexcept {
            auto& result = *static_cast<Readback*>(opaque);
            ++result.calls;
            result.exact &= result.matches(result.ready_jobs);
        };
        int cases = 0;
        for (int cutoff : {prefix, 0, total, prefix}) {
            for (bool after_all : {false, true}) {
                for (const auto& job : jobs)
                    for (int t = 0; t < job.nt; ++t)
                        std::fill_n(job.out[t], cpu::H, std::numeric_limits<float>::quiet_NaN());
                Readback check{jobs, expected, after_all ? total : cutoff};
                const bool help = caller_helps_prefix && !after_all;
                int caller_jobs = 0;
                const cpu::ExpertPool::DecodePublication publication{
                    cutoff, ready, &check, after_all, help, &caller_jobs};
                require(pool.run_decode_native_by_expert(*format, jobs.data(), total, &publication),
                        "publication schedule refused a captured layer");
                require(check.calls == 1 && check.exact && check.matches(total),
                        "publication callback or final result differs from serial native output");
                require(caller_jobs >= 0 && caller_jobs <= (help ? cutoff : 0),
                        "caller work exceeded the admitted publication prefix");
                for (const auto& out : outputs) out->check();
                ++cases;
            }
        }
        for (const auto& in : acts) if (in) in->check();
        if (report)
            std::cout << "{\"kind\":\"publication_input\",\"jobs\":" << total << ",\"prefix_jobs\":" << prefix
                      << ",\"gu\":" << format->gu_type << ",\"logical_bytes\":" << total * format->bytes
                      << ",\"cases\":" << cases << ",\"bitwise\":true}" << std::endl;
    }
#endif
};

constexpr int locality_jobs = 8, locality_banks = 4, locality_observed_passes = 32;

constexpr size_t locality_huge_bytes = 2u << 20;

struct MappingDeleter {
    size_t bytes;
    void operator()(uint8_t* base) const { munmap(base, bytes); }
};

using WeightMapping = std::unique_ptr<uint8_t, MappingDeleter>;

WeightMapping map_locality_weights(size_t extent) {
    auto* mapping = static_cast<uint8_t*>(mmap(nullptr, extent, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    require(mapping != MAP_FAILED, "map locality weight guard area");
    return WeightMapping(mapping, MappingDeleter{extent});
}

size_t locality_huge_backing(const uint8_t* base, size_t extent) {
    std::ifstream maps("/proc/self/smaps");
    require(maps.good(), "read process mapping page sizes");
    const auto start = reinterpret_cast<uintptr_t>(base);
    bool found = false;
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) == 2) {
            require(!found, "missing weight mapping page-size accounting");
            found = lo == start;
            if (found) require(hi - lo == extent, "weight mapping extent changed");
        } else if (found && line.starts_with("AnonHugePages:")) {
            unsigned long kib = 0;
            require(std::sscanf(line.c_str(), "AnonHugePages: %lu kB", &kib) == 1 && kib <= extent / 1024,
                    "weight mapping huge-page extent");
            return kib * 1024;
        }
    }
    throw std::runtime_error("weight mapping missing from smaps");
}

void replay_locality(ReplayBatch& batch, cpu::ExpertPool& pool, int batch_index, std::string_view layout, bool timing) {
    require(batch.jobs.size() >= locality_jobs, "locality descriptor must supply eight jobs");
    batch.jobs.resize(locality_jobs);
    batch.outputs.resize(locality_jobs);
    batch.validate(pool);
    const uint64_t blob_bytes = batch.format->bytes;
    const bool page_trial = layout == "4k" || layout == "thp";
    const bool rotating = layout != "hot";
    const size_t stride = ((blob_bytes + 3 * guard - 1) / guard) * guard;
    const size_t useful_extent = stride * locality_jobs * locality_banks;
    const size_t mapped_extent = (useful_extent + locality_huge_bytes - 1) / locality_huge_bytes * locality_huge_bytes;
    WeightMapping mapping(nullptr, MappingDeleter{0});
    uint8_t* backing = nullptr;
    if (page_trial) {
        // Keep the same PMD-aligned extent, address stride and guard mappings on both arms.
        mapping = map_locality_weights(mapped_extent + 2 * locality_huge_bytes);
        const auto first = reinterpret_cast<uintptr_t>(mapping.get());
        const auto aligned = (first + locality_huge_bytes) / locality_huge_bytes * locality_huge_bytes;
        backing = reinterpret_cast<uint8_t*>(aligned);
        require(mprotect(backing, mapped_extent, PROT_READ | PROT_WRITE) == 0, "enable locality weight mapping");
        require(madvise(backing, mapped_extent, layout == "thp" ? MADV_HUGEPAGE : MADV_NOHUGEPAGE) == 0,
                "set locality weight page policy");
        std::memset(backing, 0, mapped_extent);
    }
    struct Bank {
        std::array<std::unique_ptr<Buffer>, locality_jobs> blobs;
        std::array<cpu::ExpertJobMulti, locality_jobs> jobs;
    };
    std::array<Bank, locality_banks> banks;
    std::array<std::vector<float>, locality_jobs> expected;
    int entries = 0;
    for (int e = 0; e < locality_jobs; ++e) {
        const auto& job = batch.jobs[e];
        expected[e].assign(job.out[0], job.out[0] + job.nt * cpu::H);
        entries += job.nt;
        for (size_t b = 0; b < banks.size(); ++b) {
            auto& bank = banks[b];
            bank.blobs[e] = std::make_unique<Buffer>(blob_bytes, backing ? backing + stride * (b * locality_jobs + e) : nullptr);
            std::memcpy(bank.blobs[e]->data(), job.blob, blob_bytes);
            bank.jobs[e] = job;
            bank.jobs[e].blob = rotating ? bank.blobs[e]->data() : banks[0].blobs[e]->data();
        }
    }
    auto run = [&](Bank& bank) {
        pool.run_split_multi_native(*batch.format, bank.jobs.data(), locality_jobs, cpu::NativeGuPhase::Decode);
    };
    auto pass = [&] { for (auto& bank : banks) run(bank); };
    auto validate = [&] {
        for (auto& bank : banks) {
            for (const auto& job : bank.jobs)
                std::fill_n(job.out[0], job.nt * cpu::H, std::numeric_limits<float>::quiet_NaN());
            run(bank);
            for (int e = 0; e < locality_jobs; ++e) {
                bank.blobs[e]->check();
                batch.outputs[e]->check();
                require(std::memcmp(bank.blobs[e]->data(), batch.jobs[e].blob, blob_bytes) == 0 &&
                        std::equal(expected[e].begin(), expected[e].end(), bank.jobs[e].out[0]),
                        "locality changed packed weights or serial output");
            }
        }
        for (const auto& act : batch.acts) if (act) act->check();
    };
    validate();
    const uint64_t work = locality_jobs * locality_banks;
    const std::string arm(layout);
    std::cout << "{\"kind\":\"locality_input\",\"batch\":" << batch_index
              << ",\"layout\":\"" << arm << "\",\"gu\":" << batch.format->gu_type
              << ",\"down\":" << batch.format->d_type << ",\"jobs\":" << locality_jobs
              << ",\"entries\":" << entries << ",\"logical_bytes\":" << work * blob_bytes
              << ",\"allocated_bytes\":" << work * blob_bytes
              << ",\"address_bytes\":" << (rotating ? work : locality_jobs) * blob_bytes
              << ",\"serial_output_equal\":true}" << std::endl;
    const auto report_backing = [&](std::string_view stage) {
        const auto huge = locality_huge_backing(backing, mapped_extent);
        std::cout << "{\"kind\":\"locality_pages\",\"stage\":\"" << stage << "\",\"mapped_bytes\":" << mapped_extent
                  << ",\"huge_bytes\":" << huge << '}\n';
        require(layout == "thp" ? huge >= mapped_extent - mapped_extent / 10 : huge == 0,
                "actual locality weight page coverage differs from the comparison plan");
    };
    if (page_trial) report_backing("before");
    const auto before = pool.service_snapshot();
    require(before.enabled != timing, "use worker census only for the untimed locality check");
    if (timing) {
        measure(pass, work * blob_bytes, work,
                "\"mode\":\"locality\",\"threads\":5,\"layout\":\"" + std::string(arm) + "\"", &pool, true);
    } else {
        for (int i = 0; i < locality_observed_passes; ++i) pass();
        const auto after = pool.service_snapshot();
        require(before.valid && after.valid, "invalid locality worker census");
        std::cout << "{\"kind\":\"locality_workers\",\"passes\":" << locality_observed_passes << ",\"slots\":[";
        bool comma = false;
        cpu::service::Counts full;
        for (size_t i = 0; i < after.threads.size(); ++i) {
            cpu::service::Counts count;
            require(cpu::service::subtract(after.threads[i].total, before.threads[i].total, count) &&
                    cpu::service::add(full, count), "inconsistent locality worker counts");
            if (count.calls == 0) continue;
            require(after.threads[i].tid > 0 && (i < 5 || i == cpu::service::kWorkers), "unexpected locality worker");
            std::cout << (comma ? "," : "") << "{\"slot\":" << i << ",\"calls\":" << count.calls
                      << ",\"rows\":" << count.rows << ",\"token_rows\":" << count.token_rows
                      << ",\"wall_ns\":" << count.wall_ns << ",\"cpu_ns\":" << count.cpu_ns << "}";
            comma = true;
        }
        require(full.rows == locality_observed_passes * work * (2 * cpu::FF + cpu::H) &&
                full.token_rows == locality_observed_passes * locality_banks * entries * (2 * cpu::FF + cpu::H),
                "locality worker census lost rows");
        std::cout << "]}" << std::endl;
    }
    validate();
    if (page_trial) report_backing("after");
}

#ifdef STRATA_CPU_IQ3XXS_SIGN_FIXTURE
void report_iq3_sign_replay(std::span<ReplayBatch> batches, cpu::ExpertPool& pool, bool timing) {
    const std::string_view selector(std::getenv("STRATA_IQ3_PAIR"));
    const auto before = cpu::iq3_gu_audit_snapshot();
    require(before.enabled != timing && !before.overflow, "separate IQ3 dispatch audit from timing");
    if (before.enabled) {
        for (auto& batch : batches) batch.run(pool);
    }
    const auto after = cpu::iq3_gu_audit_snapshot();
    require(after.enabled == before.enabled && !after.overflow && after.nt1_rows >= before.nt1_rows &&
            after.pair_rows >= before.pair_rows && after.expanded_rows >= before.expanded_rows,
            "invalid IQ3 dispatch counts");
    uint64_t digest = 14695981039346656037ULL;
    for (const auto& batch : batches) {
        for (const auto& job : batch.jobs) {
            for (int t = 0; t < job.nt; ++t) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(job.out[t]);
                for (size_t i = 0; i < cpu::H * sizeof(float); ++i)
                    digest = (digest ^ bytes[i]) * 1099511628211ULL;
            }
        }
    }
    std::cout << "{\"kind\":\"iq3_sign_replay\",\"selector\":\"" << selector
              << "\",\"audit\":" << (after.enabled ? "true" : "false")
              << ",\"nt1_rows\":" << after.nt1_rows - before.nt1_rows
              << ",\"pair_rows\":" << after.pair_rows - before.pair_rows
              << ",\"expanded_rows\":" << after.expanded_rows - before.expanded_rows
              << ",\"output_fnv64\":" << digest << "}\n";
}
#endif

void route_replay(const char* descriptor, const cpu::CpuTopology& topo, int threads, bool timing,
                  int locality_batch = -1, std::string_view layout = {}, std::string_view schedule = {},
                  std::string_view contention = {}, cpu::PoolAffinity affinity = cpu::PoolAffinity::All) {
    const bool smt = affinity == cpu::PoolAffinity::WorkerSmt;
    const bool host_works = threads == 6 || smt;
    const int workers = threads - static_cast<int>(host_works);
    require(workers <= static_cast<int>(topo.worker_cores.size()), "insufficient pinned replay workers");
    cpu::ExpertPool pool(workers, true, host_works, affinity);
    require(pool.workers() == workers && pool.host_works() == host_works, "replay pool topology");
    pin(topo.host_core);
    std::ifstream in(descriptor);
    std::string version;
    in >> version;
    require(in.good() && version == (smt ? "strata-expert-replay-v2" : "strata-expert-replay-v1"),
            "replay descriptor version");
    std::array<ReplayLayer, 3> layer_storage;
    auto layers = std::span(layer_storage).first(smt ? 3 : 2);
    for (auto& layer : layers) layer.open_source(in, smt);
    if (smt) {
        require(layers[0].format.gu_type == 18 && layers[1].format.gu_type == 21 && layers[2].format.gu_type == 22,
                "expected all three Gate/Up formats in the replay");
    }
    std::array<ReplayBatch, 12> batch_storage;
    auto batches = std::span(batch_storage).first(4 * layers.size());
    for (auto& batch : batches) batch.read(in, layers);
    in >> std::ws;
    require(in.eof(), "trailing replay instructions");

    const std::vector<int> worker_cores(topo.worker_cores.begin(), topo.worker_cores.begin() + workers);
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    if (schedule == "publication") {
        verify_placement(topo.host_core, worker_cores);
        report_placement(topo.host_core, worker_cores, host_works);
        for (auto& batch : batches) if (batch.width == 4) batch.validate_publication(pool);
        for (const auto& layer : layers)
            for (const auto& blob : layer.weights) if (blob) blob->check();
        verify_placement(topo.host_core, worker_cores);
        return;
    }
#endif
    if (locality_batch >= 0) {
        verify_placement(topo.host_core, worker_cores);
        report_placement(topo.host_core, worker_cores, host_works);
        replay_locality(batches[locality_batch], pool, locality_batch, layout, timing);
        for (const auto& layer : layers)
            for (const auto& blob : layer.weights) if (blob) blob->check();
        verify_placement(topo.host_core, worker_cores);
        return;
    }

    const bool handoff = schedule.starts_with("handoff-");
    const bool iq3_signs = schedule == "iq3-signs";
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    const bool caller_helps_prefix = schedule == "handoff-prefix-help";
    const bool early = schedule == "handoff-early" || caller_helps_prefix;
#endif
    uint64_t jobs = 0, entries = 0, visits = 0, unique_blobs = 0, unique_bytes = 0;
    size_t replay_count = 0;
    for (const auto& batch : batches) {
        if (handoff && batch.width != 4) continue;
        ++replay_count;
        jobs += batch.jobs.size();
        visits += batch.jobs.size() * batch.format->bytes;
        for (const auto& job : batch.jobs) entries += job.nt;
    }
    for (const auto& layer : layers)
        for (const auto& blob : layer.weights)
            if (blob) { ++unique_blobs; unique_bytes += blob->bytes; }
    const bool by_expert = schedule == "by-expert" || schedule == "handoff-expert";
    const std::string schedule_field = schedule.empty() ? "" : ",\"schedule\":\"" + std::string(schedule) + "\"";
    auto validate = [&] {
        for (auto& batch : batches) {
            if (handoff && batch.width != 4) continue;
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
            if (early) {
                batch.validate_publication(pool, false, caller_helps_prefix);
                continue;
            }
#endif
            batch.validate(pool, by_expert);
        }
        for (const auto& layer : layers)
            for (const auto& blob : layer.weights) if (blob) blob->check();
        verify_placement(topo.host_core, worker_cores);
    };
    validate();
    report_placement(topo.host_core, worker_cores, host_works);
    std::cout << "{\"kind\":\"replay_input\",\"batches\":" << replay_count << ",\"jobs\":" << jobs
              << ",\"entries\":" << entries << ",\"logical_bytes\":" << visits
              << ",\"unique_blobs\":" << unique_blobs << ",\"unique_bytes\":" << unique_bytes
              << ",\"threads\":" << threads << ",\"host_works\":" << (host_works ? "true" : "false")
              << ",\"serial_output_equal\":true,\"verified_affinity\":true" << schedule_field << '}' << std::endl;
    if (!contention.empty()) {
        require(threads == 4 && topo.worker_cores.size() >= 5, "contention requires a spare physical core");
        const auto pass = [&] { for (auto& batch : batches) batch.run(pool, false); };
        const int contender_core = topo.worker_cores[4];
        with_replay_contention(contention, contender_core, [&] {
            if (timing)
                measure(pass, visits, jobs, "\"mode\":\"replay\",\"threads\":4", &pool, true,
                        nullptr, contention_passes);
            else
                pass();
        });
        validate();
        return;
    }
    if (timing) {
        const auto fields = "\"mode\":\"replay\",\"threads\":" + std::to_string(threads) + schedule_field;
        const auto full_fields = schedule.empty() && !smt ? fields : fields + ",\"gu\":0,\"width\":0";
        if (!handoff)
            measure([&] { for (auto& batch : batches) batch.run(pool, by_expert); },
                    visits, jobs, full_fields, &pool, true);
        if (smt) {
            for (const auto& layer : layers) {
                std::vector<ReplayBatch*> selected;
                uint64_t format_jobs = 0;
                for (auto& batch : batches) {
                    if (batch.format != &layer.format) continue;
                    selected.push_back(&batch);
                    format_jobs += batch.jobs.size();
                }
                require(selected.size() == 4, "expected four captured batches per Gate/Up format");
                const auto format_fields = fields + ",\"gu\":" + std::to_string(layer.format.gu_type) + ",\"width\":0";
                measure([&] { for (auto* batch : selected) batch->run(pool, false); },
                        format_jobs * layer.format.bytes, format_jobs, format_fields, &pool, true);
            }
        }
        if (!schedule.empty()) {
            for (int gu : {18, 21}) for (int width : {2, 4}) {
                if ((handoff && width != 4) || (iq3_signs && gu != 18)) continue;
                std::vector<ReplayBatch*> selected;
                uint64_t shape_bytes = 0, shape_jobs = 0;
                for (auto& batch : batches) {
                    if (batch.format->gu_type != gu || batch.width != width) continue;
                    selected.push_back(&batch);
                    shape_jobs += batch.jobs.size();
                    shape_bytes += batch.jobs.size() * batch.format->bytes;
                }
                require(selected.size() == 2, "expected two captured batches per scheduling shape");
                const auto shape_fields = fields + ",\"gu\":" + std::to_string(gu)
                    + ",\"width\":" + std::to_string(width);
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
                if (early) {
                    PublicationTiming stats;
                    const std::array<int, 2> prefixes{selected[0]->first_pair_prefix(), selected[1]->first_pair_prefix()};
                    measure([&] {
                        for (size_t i = 0; i < selected.size(); ++i)
                            selected[i]->time_publication(pool, prefixes[i], caller_helps_prefix, stats);
                    }, shape_bytes, shape_jobs, shape_fields, &pool, true, &stats);
                    continue;
                }
#endif
                measure([&] { for (auto* batch : selected) batch->run(pool, by_expert); },
                        shape_bytes, shape_jobs, shape_fields, &pool, true);
            }
        }
        validate();
    }
#ifdef STRATA_CPU_IQ3XXS_SIGN_FIXTURE
    if (iq3_signs) report_iq3_sign_replay(batches, pool, timing);
#endif
}

int main(int argc,char** argv) try {
    std::cout<<std::setprecision(12);
    const auto topo=cpu::detect_cpu_topology(true);
    require(topo.host_core>=0 && topo.worker_cores.size()>=5,"six physical CPUs required");
#ifdef STRATA_DECODE_EXPERT_SCHEDULE
    if (argc == 3 && std::string_view(argv[1]) == "replay-publication-check") {
        route_replay(argv[2], topo, 5, false, -1, {}, "publication");
    } else if (argc == 6 && std::string_view(argv[1]) == "replay-handoff") {
        const std::string_view arm(argv[3]), mode(argv[5]);
        const std::string_view threads(argv[4]);
        const bool prefix_help = arm == "handoff-prefix-help";
        const bool existing_arm = arm == "handoff-split" || arm == "handoff-expert" || arm == "handoff-early";
        require(((prefix_help && threads == "6") || (existing_arm &&
                (threads == "5" || (threads == "6" && arm == "handoff-split")))) &&
                (mode == "measure" || mode == "check"), "width-four handoff replay arm");
        route_replay(argv[2], topo, threads == "6" ? 6 : 5, mode == "measure", -1, {}, arm);
    } else if (argc == 5 && std::string_view(argv[1]) == "replay-schedule") {
        const std::string_view schedule(argv[3]), mode(argv[4]);
        require((schedule == "split" || schedule == "by-expert") &&
                (mode == "measure" || mode == "check"), "expert schedule replay arm");
        route_replay(argv[2], topo, 6, mode == "measure", -1, {}, schedule);
    } else
#endif
#ifdef STRATA_CPU_IQ3XXS_SIGN_FIXTURE
    if (argc == 4 && std::string_view(argv[1]) == "replay-iq3-signs") {
        const std::string_view mode(argv[3]);
        const char* value = std::getenv("STRATA_IQ3_PAIR");
        const std::string_view selector = value ? value : "";
        require((selector == "0" || selector == "1" || selector == "expanded" || selector == "width4-table" ||
                selector == "width2-expanded" || selector == "by-width" || selector == "table-width2-expanded") &&
                (mode == "check" || mode == "measure"),
                "set the IQ3 sign selector before launching one replay stage");
        route_replay(argv[2], topo, 5, mode == "measure", -1, {}, "iq3-signs");
    } else
#endif
    if (argc == 5 && std::string_view(argv[1]) == "replay") {
        const int threads = std::stoi(argv[3]);
        const std::string_view mode(argv[4]);
        require(threads >= 1 && threads <= 6 && (mode == "measure" || mode == "check"), "replay arm");
        route_replay(argv[2], topo, threads, mode == "measure");
    } else if (argc == 5 && std::string_view(argv[1]) == "replay-smt") {
        const int workers = std::stoi(argv[3]);
        const std::string_view mode(argv[4]);
        require((workers == 5 || workers == 7 || workers == 10) && (mode == "measure" || mode == "check"),
                "SMT replay arm");
        const auto smt = cpu::detect_cpu_topology(true, cpu::PoolAffinity::WorkerSmt);
        require(!smt.is_hybrid && smt.p_cores == 6 && smt.p_threads == 12 &&
                smt.host_core == topo.host_core && topo.worker_cores.size() == 5 && smt.worker_cores.size() == 10 &&
                std::equal(topo.worker_cores.begin(), topo.worker_cores.end(), smt.worker_cores.begin()),
                "expected five primary and five sibling workers");
        route_replay(argv[2], smt, workers + 1, mode == "measure", -1, {}, {}, {}, cpu::PoolAffinity::WorkerSmt);
    } else if (argc == 5 && std::string_view(argv[1]) == "replay-contention") {
        const std::string_view arm(argv[3]), mode(argv[4]);
        require((arm == "quiet" || arm == "cached" || arm == "stream") &&
                (mode == "measure" || mode == "check"), "expert replay contention arm");
        route_replay(argv[2], topo, 4, mode == "measure", -1, {}, {}, arm);
    } else if (argc == 6 && std::string_view(argv[1]) == "replay-locality") {
        const int batch = std::stoi(argv[3]);
        const std::string_view layout(argv[4]), mode(argv[5]);
        require((batch == 4 || batch == 5) && (layout == "hot" || layout == "rotate" || layout == "4k" || layout == "thp") &&
                (mode == "measure" || mode == "check"), "locality replay arm");
        route_replay(argv[2], topo, 5, mode == "measure", batch, layout);
    } else if (argc == 5 && std::string_view(argv[1]) == "replay-scan") {
        const int threads = std::stoi(argv[2]);
        const auto bytes = std::stoull(argv[3]);
        const std::string_view mode(argv[4]);
        require(threads >= 1 && threads <= 6 && bytes <= (512ull << 20) &&
                (mode == "measure" || mode == "check"), "replay scan arm");
        const int workers = threads == 6 ? 5 : threads;
        std::vector<int> cores(topo.worker_cores.begin(), topo.worker_cores.begin() + workers);
        if (threads == 6) cores.insert(cores.begin(), topo.host_core);
        pin(topo.host_core);
        ram_scan(cores, static_cast<size_t>(bytes), topo.host_core, mode == "measure");
    } else if(argc==3 && std::string(argv[1])=="scan") {
        std::vector<int> ids; std::string s=argv[2]; size_t at=0;
        while(at<s.size()) { size_t end=s.find(',',at); ids.push_back(std::stoi(s.substr(at,end-at))); if(end==std::string::npos)break; at=end+1; }
        require((ids.size()>=1 && ids.size()<=6) || ids.size()==12,"scan thread count");
        cpu_set_t allowed;CPU_ZERO(&allowed);
        require(sched_getaffinity(0,sizeof allowed,&allowed)==0,"scan allowed CPUs");
        require(std::all_of(ids.begin(),ids.end(),[&](int c){return c>=0 && c<CPU_SETSIZE && CPU_ISSET(c,&allowed);}),
                "scan CPU outside allowed affinity");
        auto unique=ids;std::sort(unique.begin(),unique.end());
        require(std::adjacent_find(unique.begin(),unique.end())==unique.end(),"duplicate scan CPU");
        ram_scan(ids);
    } else {
        require(argc==11,"expected shard gu down gate_offset up_offset down_offset bytes workers check|measure");
        Inputs input(argv[1],std::stoi(argv[2]),std::stoi(argv[3]),std::stoull(argv[4]),std::stoull(argv[5]),std::stoull(argv[6]),std::stoull(argv[7]));
        const int workers=std::stoi(argv[8]); const bool host=workers==5;
        require(workers==1 || workers==5,"worker arm");
        const bool timing=std::string(argv[9])=="measure"; require(timing || std::string(argv[9])=="check","mode");
        require(std::string(argv[10])=="20261020","schedule version");
        cpu::ExpertPool pool(workers,true,host); pin(topo.host_core);
        std::cout<<"{\"kind\":\"placement\",\"workers\":"<<pool.workers()<<",\"host_works\":"<<(host?"true":"false")<<",\"host_cpu\":"<<topo.host_core<<",\"worker_cpus\":[";
        for(int i=0;i<workers;++i) std::cout<<(i?",":"")<<topo.worker_cores[i]; std::cout<<"]}"<<std::endl;
        for(int nt=1;nt<=4;++nt) {
            const auto v=input.validate(pool,nt);
            std::cout<<"{\"kind\":\"validation\",\"nt\":"<<nt<<",\"gu_rel_l1\":"<<v[0]<<",\"down_rel_l1\":"<<v[1]<<",\"pool_rel_l1\":"<<v[2]<<",\"q2_ggml_scale_gap\":"<<v[3]<<",\"finite_canaries\":true}"<<std::endl;
        }
        std::vector<std::pair<int,bool>> cells;
        for(int nt=1;nt<=4;++nt) for(bool stream:{false,true}) cells.emplace_back(nt,stream);
        std::mt19937 rng(20261020); std::shuffle(cells.begin(),cells.end(),rng);
        if(timing) for(auto [nt,stream]:cells) {
            const int n=stream?input.count:group;
            std::vector<int> order(n/group); std::iota(order.begin(),order.end(),0); std::shuffle(order.begin(),order.end(),rng);
            for(auto& j:input.jobs) j.nt=nt;
            auto pass=[&] {
                for(int i:order) { input.quant(nt); pool.run_split_multi_native(input.fmt,input.jobs.data()+i*group,group); }
            };
            measure(pass,input.fmt.bytes*n,n,"\"mode\":\""+std::string(stream?"stream":"hot")+"\",\"nt\":"+std::to_string(nt)+",\"working_set_bytes\":"+std::to_string(input.fmt.bytes*n),&pool);
            input.check(n,nt); input.validate(pool,nt);
        }
    }
    std::cout<<"{\"kind\":\"closed\",\"passed\":true}"<<std::endl; return 0;
} catch(const std::exception& e) { std::cerr<<"CPU calibration failed: "<<e.what()<<std::endl; return 1; }
