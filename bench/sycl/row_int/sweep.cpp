#include "sweep.hpp"
#include "../../../include/strata/sycl/qwen4_row_prefill.hpp"
#include <chrono>
#include <cstring>
#include <future>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace row_prefill_trial {
using namespace strata::sycl_backend::qwen4_row;
namespace pp = strata::sycl_backend::qwen4_row::prefill;
constexpr int n=32768, hits=n*8;
constexpr size_t tail_bytes=256*Layout::stride(39);
static_assert(Layout::offset(39)+tail_bytes==Layout::total_bytes);

// Only the prompt path owns this allocation. The native decode slots keep
// their original layout across lending, refill and the final verification.
Resident preload(sycl::queue& q) {
    auto mode=std::getenv("STRATA_ROW_SWEEP");
    if(!mode || (*mode!='7' && *mode!='8')) return {};
    auto start=std::chrono::steady_clock::now();
    auto root=std::getenv("STRATA_ROW_OVERLAY");
    if(!root || mode[1] || !q.is_in_order()) throw std::runtime_error("resident setup");
    if(tail_bytes>q.get_device().get_info<sycl::info::device::max_mem_alloc_size>())
        throw std::runtime_error("resident exceeds device allocation limit");
    auto context=q.get_context();
    auto release=[context](uint8_t* p) { if(p) sycl::free(p,context); };
    Resident device(sycl::aligned_alloc_device<uint8_t>(64,tail_bytes,q),release);
    Resident host(sycl::aligned_alloc_host<uint8_t>(64,tail_bytes,q),release);
    if(!device || !host) throw std::bad_alloc();
    std::ifstream source(std::filesystem::path(root)/"experts.bin",std::ios::binary);
    if(!source.seekg(Layout::offset(39)) ||
       !source.read(reinterpret_cast<char*>(host.get()),tail_bytes) || source.peek()!=EOF)
        throw std::runtime_error("resident extent");
    q.memcpy(device.get(),host.get(),tail_bytes).wait_and_throw();
    host.reset();
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::fprintf(stderr,"ROWRESIDENT layer=39 bytes=%zu preload_ms=%.3f\n",tail_bytes,ms);
    return device;
}

struct Sweep {
    Resident resident;
    size_t reused=0;
    bool early() const {
        const char* v=std::getenv("STRATA_ROW_EARLY");
        return mode==6 || mode==8 || (mode==5 && v && *v=='1');
    }
    uint8_t* current() const { return resident && layer==39 ? resident.get() : weights; }
    sycl::queue& q;
    int mode,layer=-1,offset=hits;
    size_t sent=0,allocated=0;
    std::vector<void*> owned;
    std::vector<float> signs;
    std::vector<pp::Link> plan;
    std::vector<int> last;
    const uint8_t* map=nullptr;
    uint8_t* weights;
    uint8_t* stage=nullptr;
    const uint8_t* records[256]{};
    int retained=0;
    std::future<void> pending;
    bool check_copy=std::getenv("STRATA_ROW_CHECK_COPY")!=nullptr;
    bool profile=std::getenv("STRATA_ROW_CLOCK")!=nullptr;
    using Clock=std::chrono::steady_clock;
    Clock::time_point projected;
    double prepare_ms=0,copy_ms=0,work_ms=0;
    static double ms(Clock::time_point t) {
        return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    }
    float *device_signs,*reference=nullptr;
    pp::Token* bank;
    pp::Panel* panels;
    pp::Link* links;
    int* bad;
    uint32_t* scratch=nullptr;

    explicit Sweep(sycl::queue& queue,int route):q(queue),mode(route),signs(Layout::sign_count),
        plan(hits),last(n,-1) { owned.reserve(9); }
    ~Sweep() {
        if(pending.valid()) pending.wait();
        q.wait();
        for(auto p:owned) sycl::free(p,q);
        if(map) munmap(const_cast<uint8_t*>(map),Layout::total_bytes);
    }
    template<class T> T* allocate(size_t count) {
        auto p=sycl::aligned_alloc_device<T>(64,count,q);
        if(!p) throw std::bad_alloc();
        allocated+=count*sizeof(T);
        owned.push_back(p);
        return p;
    }
    void init(std::filesystem::path root) {
        auto path=root/"experts.bin";
        std::ifstream h(root/"native_experts.txt"),s(root/"row-signs.bin",std::ios::binary);
        if(!s.read(reinterpret_cast<char*>(signs.data()),signs.size()*4) || s.peek()!=EOF)
            throw std::runtime_error("row signs");
        Layout::validate(h,std::filesystem::file_size(path),signs);
        int fd=::open(path.c_str(),O_RDONLY);
        if(fd<0) throw std::runtime_error("row open");
        auto p=mmap(nullptr,Layout::total_bytes,PROT_READ,MAP_PRIVATE,fd,0);
        ::close(fd);
        if(p==MAP_FAILED) throw std::runtime_error("row mmap");
        map=static_cast<const uint8_t*>(p);
        weights=allocate<uint8_t>(256*Layout::stride(5));
        device_signs=allocate<float>(signs.size());
        panels=allocate<pp::Panel>(1088);
        bank=allocate<pp::Token>(n);
        links=allocate<pp::Link>(8192);
        bad=allocate<int>(1);
        scratch=allocate<uint32_t>(pp::byte_scratch_words);
        if(mode==3) reference=allocate<float>(8192*2048);
        if(mode>=4) {
            stage=sycl::aligned_alloc_host<uint8_t>(64,256*Layout::stride(5),q);
            if(!stage) throw std::bad_alloc();
            owned.push_back(stage);
        }
        if(profile && check_copy) throw std::runtime_error("copy observers overlap");
        q.memcpy(device_signs,signs.data(),signs.size()*4);
        q.memset(bad,0,4);
    }
};

std::shared_ptr<Sweep> open(sycl::queue& q,const Resident& resident,int64_t rows,int64_t layers,int64_t width,int64_t k,int64_t experts) {
    auto route=std::getenv("STRATA_ROW_SWEEP");
    if(!route || !*route || route[1] || *route<'0' || *route>'8' || rows!=n || layers!=40 ||
       width!=2048 || k!=8 || experts!=256 || !q.is_in_order() ||
       q.get_device().get_info<sycl::info::device::name>().find("B570")==std::string::npos)
        throw std::runtime_error("unsupported row sweep");
    if(*route=='0') return {};
    auto root=std::getenv("STRATA_ROW_OVERLAY");
    if(!root) throw std::runtime_error("missing row overlay");
    auto state=std::make_shared<Sweep>(q,*route-'0');
    if(bool(resident)!=(*route>='7') || (resident &&
       sycl::get_pointer_type(resident.get(),q.get_context())!=sycl::usm::alloc::device))
        throw std::runtime_error("row cache missing or wrong context");
    state->resident=resident;
    state->init(root);
    if(state->early()) {
        state->pending=std::async(std::launch::async,[s=state.get()] {
            std::memcpy(s->stage,s->map,256*Layout::stride(0));
        });
    }
    return state;
}

void begin(Sweep& s,int layer,const uint16_t* x,const uint8_t* const* live) {
    if(s.offset!=hits || layer!=s.layer+1 || layer>=40 || !x) throw std::runtime_error("layer order");
    s.layer=layer;
    s.offset=0;
    const size_t stride=Layout::stride(layer),bytes=256*stride;
    auto src=s.map+Layout::offset(layer);
    auto start=Sweep::Clock::time_point{};
    if(s.profile) {
        s.q.wait_and_throw();
        start=Sweep::Clock::now();
    }
    const bool cached=s.resident && layer==39;
    if(!cached && s.stage) {
        if(s.mode>=5 && (layer>0 || s.early())) s.pending.get();
        else std::memcpy(s.stage,src,bytes);
    }
    if(s.profile) {
        s.prepare_ms+=Sweep::ms(start);
        start=Sweep::Clock::now();
    }
    sycl::event uploaded;
    for(int e=0;e<256;++e) s.records[e]=s.current()+e*stride;
    bool submitted=false;
    if(cached) s.reused+=bytes;
    else if(live) {
        if(s.mode!=5 || !s.stage) throw std::runtime_error("row reuse mode");
        // The slot loan is fixed throughout this sweep. Keep the staged
        // layout sparse so every missing run can use one contiguous copy.
        for(int e=0;e<256;) {
            if(live[e]) {
                s.records[e]=live[e];
                s.reused+=stride;
                ++s.retained;
                ++e;
            } else {
                int first=e;
                while(e<256 && !live[e]) ++e;
                size_t len=(e-first)*stride;
                uploaded=s.q.memcpy(s.weights+first*stride,s.stage+first*stride,len);
                submitted=true;
                s.sent+=len;
            }
        }
    }
    else {
        uploaded=s.q.memcpy(s.weights,s.stage?s.stage:src,bytes);
        submitted=true;
        s.sent+=bytes;
    }
    if(s.profile) {
        if(submitted) uploaded.wait_and_throw();
        s.copy_ms+=Sweep::ms(start);
        s.projected=Sweep::Clock::now();
    }
    // The worker owns the single pinned slab only after the prior H2D.
    // The device slab stays in order with all consumers on the same queue.
    if(s.mode>=5 && layer<(s.resident?38:39)) {
        s.pending=std::async(std::launch::async,[&s,layer,uploaded,submitted]() mutable {
            if(submitted) uploaded.wait_and_throw();
            std::memcpy(s.stage,s.map+Layout::offset(layer+1),256*Layout::stride(layer+1));
        });
    }
    if(s.check_copy && live) {
        std::vector<uint8_t> back(stride);
        for(int e=0;e<256;++e) {
            s.q.memcpy(back.data(),s.records[e],stride).wait_and_throw();
            if(std::memcmp(back.data(),src+e*stride,stride)) throw std::runtime_error("resident weight mismatch");
        }
    } else if(s.check_copy) {
        std::vector<uint8_t> back(8<<20);
        for(size_t i=0;i<bytes;i+=back.size()) {
            size_t length=std::min(back.size(),bytes-i);
            s.q.memcpy(back.data(),s.current()+i,length).wait_and_throw();
            if(std::memcmp(back.data(),src+i,length)) throw std::runtime_error("weight copy mismatch");
        }
    }
    for(int r=0;r<n;r+=2048)
        pp::prepare_bank(s.q,layer,2048,x+size_t(r)*2048,s.device_signs,s.bank+r);
}

// The engine waits on the same queue at the next routing download.
// Keep plan storage stable through that barrier, including split experts.
void group(Sweep& s,int first,int rows,int count,const int* ids,const int* sizes,
           const int* tok,const float* weight,int* dt,float* dw,float* y,float* acc) {
    if(first!=s.offset || rows<=0 || rows>8192 || first+rows>hits || count<1 || count>16)
        throw std::runtime_error("row group");
    pp::Group g;
    for(int i=0;i<count;++i) {
        if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("expert index");
        g.add(s.records[ids[i]],sizes[i]);
    }
    if(g.offset[count]!=rows) throw std::runtime_error("row coverage");
    for(int i=0;i<rows;++i)
        if(tok[i]<0 || tok[i]>=n || !std::isfinite(weight[i]) || weight[i]<0)
            throw std::runtime_error("row input");
    s.offset+=rows;
    auto& q=s.q;
    q.memcpy(dt,tok,rows*4);
    q.memcpy(dw,weight,rows*4);
    auto panels=s.panels;
    auto bad=s.bad;
    auto flags=[&] {
        q.parallel_for(sycl::range<1>(g.padded[count]),[=](sycl::id<1> i) {
            if(panels[i[0]/8].invalid[i[0]%8])
                sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(*bad).store(1);
        });
    };
    if(s.mode==1 || s.mode==3) {
        auto direct=[&]<int tiles>() {
            pp::grouped<2,tiles,32,4,128>(q,s.layer,g,nullptr,dt,s.device_signs,panels,
                                           1088,s.reference?s.reference:y,s.bank);
        };
        if(s.layer<5) direct.template operator()<4>();
        else direct.template operator()<2>();
        flags();
    }
    if(s.mode!=1) {
        pp::grouped_bytes(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                          s.scratch,pp::byte_scratch_words);
        flags();
    }
    if(auto ref=s.reference) {
        q.parallel_for(sycl::range<1>(rows*2048),[=](sycl::id<1> i) {
            if(!sycl::isfinite(y[i]) || sycl::bit_cast<uint32_t>(ref[i])!=sycl::bit_cast<uint32_t>(y[i]))
                sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::device,
                    sycl::access::address_space::global_space>(*bad).store(1);
        });
    }
    auto plan=s.plan.data()+first;
    pp::link_rows(rows,tok,s.last.data(),plan);
    q.memcpy(s.links,plan,rows*sizeof(pp::Link));
    pp::accumulate<4>(q,rows,s.links,dw,y,acc);
    if(s.profile && s.offset==hits) {
        q.wait_and_throw();
        s.work_ms+=Sweep::ms(s.projected);
    }
}
void finish(Sweep& s) {
    int bad=0;
    s.q.memcpy(&bad,s.bad,4).wait_and_throw();
    if(bad || s.layer!=39 || s.offset!=hits ||
       (s.retained ? s.retained!=1425 : s.reused!=(s.resident?tail_bytes:0)) ||
       s.sent+s.reused!=Layout::total_bytes)
        throw std::runtime_error("invalid row sweep");
    if(s.profile) std::fprintf(stderr,"ROWCLOCK prep_ms=%.3f h2d_ms=%.3f work_ms=%.3f\n",
                               s.prepare_ms,s.copy_ms,s.work_ms);
    if(s.check_copy) std::fprintf(stderr,"ROWCOPY checked=%zu\n",s.sent+s.reused);
    // Diagnostic only. The in-order status read above drains all users.
    // Keep this interval out of all throughput comparisons.
    auto settle=std::getenv("STRATA_ROW_SETTLE");
    if(settle && *settle=='1') {
        auto t=Sweep::Clock::now();
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::fprintf(stderr,"ROWSETTLE ms=%.3f\n",Sweep::ms(t));
    }
    std::fprintf(stderr,"ROWSWEEP mode=%d layers=40 sent=%zu reused=%zu allocated=%zu valid=1\n",
                 s.mode,s.sent,s.reused,s.allocated);
}
}
