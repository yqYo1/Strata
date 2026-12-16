// Qwen4 layer-major prefill routing trial. Synthetic device-resident router output.
#include "group.hpp"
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
using namespace strata::qwen4_prefill_rows;
using Counts=std::array<int,E>;
void check(bool ok,const char* what) {
    if(!ok) throw std::runtime_error(what);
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
    auto *scratch=(unsigned char*)dev(scratch_bytes(n)+256);
    q.memset(scratch,0xff,scratch_bytes(n)+256);
    auto *hc=(int*)host(E*4);
    q.memcpy(di,ids.data(),n*4);
    q.memcpy(dw,weights.data(),n*4).wait_and_throw();
    if(length==1) {
        for(int rows:{0,K-1,65537*K,K}) {
            bool rejected=false;
            try {
                prefill_reuse_bank(q,rows,dt,ds,scratch,rows==K?scratch_bytes(n)-1:SIZE_MAX,hc);
            } catch(const std::invalid_argument&) { rejected=true; }
            check(rejected,"accepted bad workspace");
        }
        for(int bad:{-1,E}) {
            q.memcpy(dt,di,n*4);
            q.memcpy(ds,dw,n*4);
            q.memcpy(dt+n-1,&bad,sizeof(bad)).wait_and_throw();
            bool rejected=false;
            try {
                prefill_reuse_bank(q,n,dt,ds,scratch,scratch_bytes(n),hc);
            } catch(const std::runtime_error& ex) {
                rejected=std::string(ex.what())=="Qwen4 prefill invalid route";
            }
            check(rejected && std::accumulate(hc,hc+E,0)==n-1,"bad route count");
        }
        std::puts("bounds PASS");
    }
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
        int reps=timed?32:1;
        int groups=0;
        Clock::duration elapsed{};
        for(int pass=0;pass<reps;++pass) {
            q.memcpy(dt,di,n*4);
            q.memcpy(ds,dw,n*4).wait_and_throw();
            auto start=Clock::now();
            if(arm==3) {
                prefill_reuse_bank(q,n,dt,ds,scratch,scratch_bytes(n),hc);
            } else if(arm==2) {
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
            elapsed+=Clock::now()-start;
        }
        std::array<unsigned char,256> guard;
        q.memcpy(guard.data(),scratch+scratch_bytes(n),256).wait_and_throw();
        check(std::all_of(guard.begin(),guard.end(),[](unsigned char v){return v==255;}),"scratch overrun");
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
        check(length<=1 || p>0,"degenerate");
        for(int i=n;i<n+64;++i) check(t[i]==-1 && std::isnan(w[i]),"tail");
        if(timed) {
            check(elapsed>=std::chrono::milliseconds(1),"short batch");
            std::printf("time %d %d %.5f\n",length,arm,
                std::chrono::duration<double,std::micro>(elapsed).count()/reps);
        } else std::printf("group PASS %d %d %d\n",length,arm,groups);
    };
    for(int arm:{0,1,2,3}) batch(arm,false);
    if(order>=0) for(int arm:{0,1,2,3,3,2,1,0,0,1,2,3,3,2,1,0}) batch(order?3-arm:arm,true);
    sycl::free(scratch,q);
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
    if(order<0) for(int tokens:{1,31,32,33,65536}) run(q,tokens,order);
    for(int tokens:{4097,33183,65535}) run(q,tokens,order);
    std::puts("PASS");
}
