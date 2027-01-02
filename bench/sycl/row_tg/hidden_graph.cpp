// Price the hidden transform by itself and between the actual projections.
// All graphs repeat 64 recorded shapes, never PP or the production queue.
#include "resident_fixture.hpp"
#include "tg_hidden.hpp"
#include <bit>
#include <limits>
#include <string_view>
#include <sycl/ext/oneapi/experimental/graph.hpp>

namespace {
namespace sx=sycl::ext::oneapi::experimental;
using Graph=sx::command_graph<sx::graph_state::executable>;
constexpr int modes=6;
constexpr size_t n_hits=plans*capacity;
constexpr size_t n_outputs=plans*stride*words;

struct Clock {
    int64_t wall,process;
    static Clock now() {
        timespec w{},c{};
        require(!clock_gettime(CLOCK_MONOTONIC_RAW,&w) &&
                !clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&c),"hidden clocks");
        auto ns=[](const timespec& x) { return int64_t(x.tv_sec)*1000000000+x.tv_nsec; };
        return {ns(w),ns(c)};
    }
};

static void launch(Device& d,int i,int t,int l,bool staged,int arm) {
    auto s=d.scratch(i);
    auto plan=d.plan(i);
    auto sign=d.sign+l*2560+words;
    int visit=staged?-1:l;
    auto issue=[&]<int n,bool direct> {
        row_tg::hidden_trial::prepare<n,direct>(d.q,t,sign,s,plan,d.status,visit);
    };
    switch(arm) {
        case 0: decode::prepare<true,true,true>(d.q,t,d.x+i*8*words,sign,s,plan,d.status,visit); break;
        case 1: issue.template operator()<128,false>(); break;
        case 2: issue.template operator()<64,false>(); break;
        case 3: issue.template operator()<128,true>(); break;
        case 4: issue.template operator()<64,true>(); break;
        case 5: issue.template operator()<32,true>(); break;
        default: throw std::logic_error("hidden operation");
    }
}

struct HiddenGraph : Fixture {
    using Fixture::Fixture;
    using State=std::array<unsigned,42>;

    State counters() {
        State out;
        d.q.memcpy(out.data(),d.status,sizeof(out)).wait_and_throw();
        return out;
    }

    Graph record(int t,int arm,bool full) {
        auto& q=d.q;
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(),q.get_device());
        graph.begin_recording(q);
        try {
            for(int i=0;i<plans;++i) {
                if(full) d.dispatch(i,t,layer,false,0);
                launch(d,i,t,layer,false,arm);
                if(full) d.dispatch(i,t,layer,true,0);
            }
        } catch(...) {
            graph.end_recording();
            throw;
        }
        graph.end_recording();
        return graph.finalize();
    }

    void reset(bool full) {
        // Recreate every packed word. Guard lanes in unused rows and
        // structure padding must retain exactly their initial poison.
        auto& q=d.q;
        if(full) q.memset(d.mem.hit,255,n_hits*sizeof(decode::Hidden));
        else {
            auto mem=d.mem.hit;
            q.parallel_for(sycl::range<1>(n_hits*sizeof(decode::Packed<512>)),[=](sycl::id<1> idx) {
                constexpr int bytes=sizeof(decode::Packed<512>);
                size_t x=idx[0];
                reinterpret_cast<uint8_t*>(&mem[x/bytes].mid)[x%bytes]=255;
            });
        }
        q.memset(d.y,255,n_outputs*sizeof(float));
        q.memset(d.status,0,sizeof(State)).wait_and_throw();
    }

    void verify(bool full,unsigned cycles) {
        State expected{};
        expected[1]=cycles*std::count_if(host.begin(),host.end(),[](auto& j){return j.count>0;});
        expected[2+layer]=plans*cycles;
        require(counters()==expected,"visits");
        check_hidden();
        d.q.memcpy(result.data(),d.y,n_outputs*sizeof(float)).wait_and_throw();
        if(full) require(!std::memcmp(result.data(),reference.data(),n_outputs*sizeof(float)),
                         "host output and borders");
        else for(float v:result) require(std::bit_cast<uint32_t>(v)==0xffffffffu,"isolated output");
    }

    void check_edges() {
        // Compare nonzero starts, untouched padding and status separately.
        constexpr int width=2;
        Jobs job{};
        std::array<decode::Hidden,capacity> h{},seen{},wanted{};
        using X=decode::Packed<words>;
        X poison{};
        auto& q=d.q;
        for(int test=0;test<7;++test) {
            std::memset(h.data(),0xa5,sizeof(h));
            job.count=test>=5?0:1;
            job.first[0]=3; job.first[1]=13;
            bool staged=(test==1 || test==3 || test==6);
            poison.invalid=int(test>=4);
            for(int j=3;j<13;++j) for(int k=0;k<512;++k) {
                h[j].gate[k]=k%2?0.f:-0.f;
                h[j].up[k]=float(j);
                if(j==3) continue;
                constexpr float tail[]={-110.f,-80.f,-79.999f,-1.f,1.f,80.f,110.f,0x1p-36f};
                h[j].gate[k]=tail[(j+3*k)%8];
                h[j].up[k]=(float(k)-256.f)*(j-8);
            }
            if(test==2 || test==3) {
                h[4].gate[511]=std::numeric_limits<float>::infinity();
                h[5].gate[222]=-std::numeric_limits<float>::infinity();
                h[6].gate[11]=std::numeric_limits<float>::quiet_NaN();
                h[7].up[0]=std::numeric_limits<float>::infinity();
                h[8].up[400]=std::numeric_limits<float>::quiet_NaN();
            }
            q.memcpy(d.jobs,&job,sizeof(job));
            q.memcpy(d.mem.x,&poison,sizeof(X));
            q.memcpy(d.mem.x+1,&poison,sizeof(X));
            for(int arm=0;arm<modes;++arm) {
                q.memcpy(d.mem.hit,h.data(),sizeof(h));
                q.memset(d.status,0,sizeof(State));
                launch(d,0,width,layer,staged,arm);
                q.memcpy(seen.data(),d.mem.hit,sizeof(seen));
                State s{};
                s[0]=(test>=2 && test<=5);
                s[1]=job.count;
                s[2+layer]=!staged;
                require(counters()==s,"invalid and visit status");
                if(!arm) {
                    std::memcpy(wanted.data(),seen.data(),sizeof(seen));
                    for(int j=0;j<capacity;++j) {
                        bool active=job.count && j>=3 && j<13;
                        if(!active) require(!std::memcmp(&seen[j],&h[j],sizeof(h[j])),"inactive edge");
                        else {
                            bool bad=(test==2 || test==3) && j>=4 && j<=8;
                            auto& mid=seen[j].mid;
                            require(mid.invalid==int(bad) && (j!=3 || mid.step==0.f),"edge row status");
                            if(bad) {
                                require(mid.step==0.f,"invalid step");
                                for(auto a:mid.a) require(!a,"invalid byte");
                                for(auto a:mid.sums) require(!a,"invalid sum");
                            }
                        }
                    }
                } else require(!std::memcmp(wanted.data(),seen.data(),sizeof(seen)),"hidden edge bits");
            }
        }
        // Edge tests changed only the first plan, not the inputs or weights.
        std::printf("edges %d %d\n",layer,7*modes);
    }

    void series(int t,int shape,bool smoke,bool full,bool reverse) {
        load_jobs(t,shape);
        parity(t,0);
        std::vector<Graph> graphs;
        for(int a=0;a<modes;++a) {
            graphs.emplace_back(record(t,a,full));
            reset(full);
            d.q.ext_oneapi_graph(graphs.back()).wait_and_throw();
            verify(full,1);
        }
        std::printf("exact %d %d %d %d %d\n",layer,t,shape,int(full),modes);
        std::fflush(stdout);
        if(smoke || shape!=0) return;
        int cycles=full?4:64;
        for(int r=0;r<2*modes;++r) {
            int start=r<modes?r:2*modes-1-r;
            int direction=((r>=modes)^reverse)?-1:1;
            for(int col=0;col<modes;++col) {
                int a=(start+modes+direction*col)%modes;
                auto& q=d.q;
                q.ext_oneapi_graph(graphs[a]);
                reset(full);
                auto before=Clock::now();
                for(int k=0;k<cycles;++k) q.ext_oneapi_graph(graphs[a]);
                q.wait_and_throw();
                auto after=Clock::now();
                verify(full,cycles);
                std::printf("ns %d %d %d %d %d %d %d %lld %lld\n",layer,t,int(full),r,col,a,
                            plans*cycles,(long long)(after.wall-before.wall),
                            (long long)(after.process-before.process));
            }
        }
        std::fflush(stdout);
    }
};

} // namespace

int main(int argc,char** argv) try {
    require(argc==4,"hidden root and controls");
    bool smoke=std::string_view(argv[2])=="check";
    bool trace=std::string_view(argv[2])=="trace";
    bool full=std::string_view(argv[2])=="chain";
    bool reverse=std::string_view(argv[3])=="1";
    require((smoke || trace || full || std::string_view(argv[2])=="hidden") &&
            (reverse || std::string_view(argv[3])=="0"),"mode");
    Device d;
    auto b=Clock::now();
    int64_t total=0;
    for(int i=0;i<8192;++i) total+=Clock::now().wall-b.wall;
    auto e=Clock::now();
    require(total>0,"clock monotonic");
    std::printf("clock %lld %lld\n",(long long)(e.wall-b.wall),(long long)(e.process-b.process));
    for(int l:{0,5}) {
        if(trace && l!=5) continue;
        HiddenGraph f(argv[1],l,d);
        f.check_edges();
        if(trace) { f.series(3,1,true,true,false); continue; }
        for(int t=1;t<=8;++t) {
            if(smoke) f.series(t,1,true,true,false);
            f.series(t,0,smoke,full || smoke,reverse);
            if(t>1) f.series(t,2,true,smoke,false);
        }
    }
    int extra;
    require(std::scanf("%d",&extra)==EOF && std::feof(stdin),"extra plan");
    std::puts("TG hidden complete");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"hidden failed: %s\n",e.what());
    return 1;
}
