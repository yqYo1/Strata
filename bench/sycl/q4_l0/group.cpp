// Qwen4 layer-major prefill routing trial. Synthetic device-resident router output.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <string>
#include <numeric>
#include <stdexcept>
#include <vector>

using Clock=std::chrono::steady_clock;
constexpr int E=256, K=8, block=256;
using Counts=std::array<int,E>;
void check(bool ok,const char* what) {
    if(!ok) throw std::runtime_error(what);
}

// Per-tile counts, then exclusive tile offsets for every expert. Input
// indices are unique within a tile. The scatter uses one bit per lane.
void prefill_group(sycl::queue& q,int n,const int* ids,const float* weights,
                   int* hist,int* counts,int* tokens,float* scales) {
    int tiles=(n+block-1)/block;
    sycl::nd_range<1> grid{sycl::range<1>(tiles*block),sycl::range<1>(block)};
    q.submit([&](sycl::handler& h){
        sycl::local_accessor<int,1> bins(E,h);
        h.parallel_for(grid,[=](sycl::nd_item<1> it){
            int i=it.get_global_linear_id(),lane=it.get_local_linear_id();
            bins[lane]=0;
            it.barrier(sycl::access::fence_space::local_space);
            if(i<n) {
                int e=ids[i];
                if(unsigned(e)<E)
                    sycl::atomic_ref<int,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                        sycl::access::address_space::local_space>(bins[e]).fetch_add(1);
            }
            it.barrier(sycl::access::fence_space::local_space);
            hist[it.get_group_linear_id()*E+lane]=bins[lane];
        });
    });
    q.parallel_for(sycl::nd_range<1>(E*block,block),[=](sycl::nd_item<1> it){
        int e=it.get_group_linear_id(), lane=it.get_local_linear_id();
        int stride=(tiles+block-1)/block;
        int begin=lane*stride,end=sycl::min(tiles,begin+stride);
        int sum=0;
        for(int j=begin;j<end;++j) sum+=hist[j*E+e];
        int off=sycl::exclusive_scan_over_group(it.get_group(),sum,sycl::plus<int>());
        for(int j=begin;j<end;++j) {
            int t=hist[j*E+e];
            hist[j*E+e]=off;
            off+=t;
        }
        if(lane==block-1) counts[e]=off;
    });
    q.parallel_for(sycl::nd_range<1>(E,E),[=](sycl::nd_item<1> it){
        int e=it.get_local_linear_id();
        counts[E+e]=sycl::exclusive_scan_over_group(it.get_group(),counts[e],sycl::plus<int>());
    });
    q.submit([&](sycl::handler& h){
        sycl::local_accessor<unsigned,1> mask(8*E,h);
        h.parallel_for(grid,[=](sycl::nd_item<1> it){
            int i=it.get_global_linear_id(),lane=it.get_local_linear_id();
            for(int w=0;w<8;++w) mask[w*E+lane]=0;
            it.barrier(sycl::access::fence_space::local_space);
            int e=i<n?ids[i]:-1;
            unsigned bit=1u<<(lane%32);
            if(unsigned(e)<E)
                sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>(mask[(lane/32)*E+e]).fetch_or(bit);
            it.barrier(sycl::access::fence_space::local_space);
            if(unsigned(e)>=E) return;
            int dest=counts[E+e]+hist[it.get_group_linear_id()*E+e];
            for(int w=0;w<lane/32;++w) dest+=sycl::popcount(mask[w*E+e]);
            dest+=sycl::popcount(mask[(lane/32)*E+e]&(bit-1));
            if(unsigned(dest)<unsigned(n)) {
                tokens[dest]=i/K;
                scales[dest]=weights[i];
            }
        });
    });
}

void run(sycl::queue& q,int length,int order) {
    int n=length*K;
    std::vector<int> ids(n);
    std::vector<float> weights(n);
    Counts expected{};
    for(int i=0;i<n;++i) {
        // Alternating hot and distributed rows. Eight distinct ids per token.
        int t=i/K;
        ids[i]=((t%3==0 ? 0 : t*101+t/13)+17*(i%K))%E;
        weights[i]=float(1+(i*73)%4093)/32768;
        ++expected[ids[i]];
    }
    auto host=[&](size_t bytes){auto p=sycl::malloc_host(bytes,q);check(p,"host");return p;};
    auto dev=[&](size_t bytes){auto p=sycl::malloc_device(bytes,q);check(p,"device");return p;};
    auto *hi=(int*)host(n*4),*ht=(int*)host(n*4);
    auto *hw=(float*)host(n*4),*hs=(float*)host(n*4);
    auto *di=(int*)dev(n*4),*dt=(int*)dev((n+64)*4);
    auto *dw=(float*)dev(n*4),*ds=(float*)dev((n+64)*4);
    auto *hist=(int*)dev(((n+255)/256)*E*4),*dc=(int*)dev(2*E*4);
    auto *hc=(int*)host(E*4);
    q.memcpy(di,ids.data(),n*4);
    q.memcpy(dw,weights.data(),n*4).wait_and_throw();
    auto cpu=[&](){
        std::fill_n(hc,E,0);
        for(int i=0;i<n;++i) {
            check(unsigned(hi[i])<E,"id");
            ++hc[hi[i]];
        }
        Counts cursor;
        std::exclusive_scan(hc,hc+E,cursor.begin(),0);
        for(int i=0;i<n;++i) {
            int p=cursor[hi[i]]++;
            ht[p]=i/K;
            hs[p]=hw[i];
        }
    };
    auto batch=[&](int arm,bool timed){
        q.memset(dt,255,(n+64)*4);
        q.memset(ds,255,(n+64)*4).wait_and_throw();
        int reps=timed?16:1;
        int groups=0;
        auto start=Clock::now();
        for(int pass=0;pass<reps;++pass) {
            if(arm==2) {
                prefill_group(q,n,di,dw,hist,dc,dt,ds);
                q.memcpy(hc,dc,E*4).wait_and_throw();
            } else {
                q.memcpy(hi,di,n*4);
                q.memcpy(hw,dw,n*4).wait_and_throw();
                cpu();
            }

            groups=0;
            int off=0,rows=0,slices=0;
            auto flush=[&](){
                if(!rows) return;
                if(arm==0) {
                    q.memcpy(dt+off,ht+off,rows*4);
                    q.memcpy(ds+off,hs+off,rows*4);
                }
                off+=rows;
                rows=slices=0;
                ++groups;
            };
            for(int e=0;e<E;++e) {
                check(unsigned(hc[e])<=unsigned(n-off-rows),"unsafe expert count");
                for(int left=hc[e];left>0;left-=8192) {
                    int r=std::min(8192,left);
                    if(slices==16 || rows+r>8192) flush();
                    ++slices;
                    rows+=r;
                }
            }
            flush();
            check(off==n,"coverage");
            if(arm==1) {
                q.memcpy(dt,ht,n*4);
                q.memcpy(ds,hs,n*4);
            }
            q.wait_and_throw();
        }
        auto elapsed=Clock::now()-start;
        check(std::equal(expected.begin(),expected.end(),hc),"counts");
        std::vector<int> t(n+64);
        std::vector<float> w(n+64);
        q.memcpy(t.data(),dt,(n+64)*4);
        q.memcpy(w.data(),ds,(n+64)*4).wait_and_throw();
        int p=0;
        for(int i=0;i<n;++i) {
            check(t[i]==ht[i] && w[i]==hs[i],"order or weight");
            if(i && t[i]<t[i-1]) ++p;
        }
        check(p>0,"degenerate");
        for(int i=n;i<n+64;++i) check(t[i]==-1 && std::isnan(w[i]),"tail");
        if(timed) {
            check(elapsed>=std::chrono::milliseconds(1),"short batch");
            std::printf("time %d %d %.5f\n",length,arm,
                std::chrono::duration<double,std::micro>(elapsed).count()/reps);
        } else std::printf("group PASS %d %d %d\n",length,arm,groups);
    };
    for(int arm:{0,1,2}) batch(arm,false);
    if(order>=0) for(int arm:{0,1,2,2,1,0,0,1,2,2,1,0}) batch(order?2-arm:arm,true);
    for(auto ptr:{hi,ht,di,dt,hist,dc,hc}) sycl::free(ptr,q);
    for(auto ptr:{hw,hs,dw,ds}) sycl::free(ptr,q);
}

int main(int argc,char** argv) {
    check(argc==2,"args");
    int order=std::stoi(argv[1]);
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list e){if(e.size()) std::abort();},
                  sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    check(name.find("B570")!=std::string::npos,"device");
    std::printf("%s order %d\n",name.c_str(),order);
    const auto t=Clock::now();
    for(int i=0;i<1000;++i) (void)Clock::now();
    check(Clock::now()-t<std::chrono::milliseconds(1),"clock");
    for(int tokens:{4097,33183,65535}) run(q,tokens,order);
    std::puts("PASS");
}
