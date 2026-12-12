// Appended to the pinned production selection translation unit for this screen only.
#include <chrono>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    using namespace strata::kernels;
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    const bool timing = argc == 2 && !std::strcmp(argv[1], "time");
    auto& queue = dpct::get_in_order_queue();
    const auto s = qsa_real_shapes();
    constexpr int cap=2051, nq=8, guard=64;
    if (!queue.is_in_order() || s.idx_dim!=128 || s.idx_block!=4 || s.idx_n_head!=4 ||
        qsa_selection_width(32768,s)!=cap) return 2;
    std::mt19937 rng(5600);
    std::vector<void*> alloc;
    auto upload = [&]<typename T>(const std::vector<T>& data) {
        auto p = sycl::malloc_device<T>(data.size(), queue);
        if (!p) throw std::bad_alloc();
        alloc.push_back(p);
        queue.memcpy(p, data.data(), sizeof(T)*data.size()).wait_and_throw();
        return p;
    };
    for (int cells : {32768,131072,1048576}) {
        const int stride=cells/4+2;
        const int arms=cells==1048576 ? 4 : 2;
        std::vector<int> steps(nq*kStepCount);
        for (int i=0;i<nq;++i) {
            const int n=cells-nq+1+i;
            auto p=steps.data()+i*kStepCount;
            p[kStepPos]=n-1;
            p[kStepNKv]=n;
            p[kStepNBid]=n/4;
            p[kStepWidth]=cap;
        }
        auto random_data=[&](int size) {
            std::vector<float> data(size);
            for (auto& x:data) x=float(int(rng()%65535)-32767)/32768;
            return upload(data);
        };
        auto keys=random_data(stride*128);
        auto dead=random_data(128);
        auto query=random_data(nq*4*128);
        auto st=upload(steps);
        std::vector<float> a(nq*stride+2*guard,-42), expected;
        std::vector<int> b(nq*cap+2*guard,-1), ids;
        auto scores=upload(a);
        auto selected=upload(b);
        auto run=[&](int mode,int reps) {
            decode_mask=mode;
            const auto start=Clock::now();
            for (int i=0;i<reps;++i) {
                qsa_block_scores(keys,dead,query,st,nq,stride,s,scores+guard,&queue);
                qsa_block_topk(scores+guard,st,nq,stride,cap,s,selected+guard,&queue);
            }
            queue.wait_and_throw();
            return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        for (int m=0;m<arms;++m) {
            queue.fill(scores,-42.f,a.size());
            queue.fill(selected,-1,b.size());
            run(m,1);
            queue.memcpy(a.data(),scores,a.size()*sizeof(float)).wait_and_throw();
            queue.memcpy(b.data(),selected,b.size()*sizeof(int)).wait_and_throw();
            for (int j=0;j<guard;++j)
                if (a[j]!=-42 || a[a.size()-1-j]!=-42 || b[j]!=-1 || b[b.size()-1-j]!=-1) return 3;
            for (int i=0;i<nq;++i) {
                const int n=steps[i*kStepCount+kStepNKv];
                for (int j=0;j<stride;++j) {
                    const float x=a[guard+i*stride+j];
                    if (j<=n/4 ? (!std::isfinite(x) || x<0) : x!=-42) return 4;
                }
                for (int j=0;j<cap;++j) {
                    const int x=b[guard+i*cap+j];
                    if (x<0 || x>=n) return 5;
                }
            }
            if (!m) { expected=a; ids=b; }
            if (b!=ids || std::memcmp(a.data(),expected.data(),a.size()*sizeof(float))) return 6;
            std::printf("exact %d %d\n",cells,m);
        }
        const int reps=cells==1048576 ? 8 : 64;
        if (timing) for (int r=0;r<12;++r) for (int j=0;j<arms;++j) {
            constexpr int order[]={0,1,3,2};
            int m=(order[j]+r)%arms;
            const double ms=run(m,reps);
            if (ms<1) return 7;
            std::printf("%d %d %d %d %.6f\n",cells,r,m,reps,ms);
        }
        for (auto p:alloc) sycl::free(p,queue);
        alloc.clear();
    }
}
