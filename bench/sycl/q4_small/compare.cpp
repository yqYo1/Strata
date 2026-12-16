#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/iq_dequant_expert.hpp"
#include "direct.hpp"
#include "bank.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata;
using namespace small_prefill;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<typename T>
struct Buffer {
    sycl::queue& q;
    size_t size;
    T* data;
    Buffer(sycl::queue& q, size_t n):q(q),size(n),data(sycl::malloc_device<T>(n+128,q)) {
        require(data!=nullptr,"device allocation");
        q.memset(data,0xff,(size+128)*sizeof(T)).wait_and_throw();
    }
    ~Buffer() { q.wait(); sycl::free(data,q); }
    Buffer(const Buffer&)=delete;
    std::vector<T> get() {
        std::vector<T> out(size+128);
        q.memcpy(out.data(),data,out.size()*sizeof(T)).wait_and_throw();
        auto* tail = reinterpret_cast<const uint8_t*>(out.data()+size);
        require(std::all_of(tail,tail+128*sizeof(T),[](uint8_t x){return x==255;}),"guard");
        out.resize(size);
        return out;
    }
};

template<typename T>
float number(T x) {
    if constexpr(sizeof(T)==2) { sycl::half h; std::memcpy(&h,&x,2); return float(h); }
    else return x;
}

template<typename T>
double error(const std::vector<T>& ref,const std::vector<T>& got,int rows,int width,int count) {
    double worst=0;
    for(int j=0;j<count;++j) {
        double diff=0,norm=0;
        for(int i=0;i<rows*width;++i) {
            int at=j*rows*width+i;
            double a=number(ref[at]), b=number(got[at]);
            require(std::isfinite(a) && std::isfinite(b),"nonfinite");
            diff+=(a-b)*(a-b); norm+=a*a;
        }
        require(norm>0,"zero norm");
        worst=std::max(worst,std::sqrt(diff/norm));
    }
    for(size_t i=rows*count*width;i<got.size();++i)
        require(std::isnan(number(got[i])),"row overrun");
    return worst;
}

int main(int argc,char** argv) try {
    require(argc==3,"args");
    int order=std::stoi(argv[1]);
    int count=order<0?2:16;
    std::atomic<bool> failed{false};
    auto* worker=dpct::get_current_device().create_in_order_queue_with_handler(
        [&](sycl::exception_list es){if(es.size()) failed.store(true);});
    require(worker && worker->is_in_order(),"queue");
    auto& q=*worker;
    auto drain=[&]{
        q.wait_and_throw();
        require(!failed.load() && !dpct::strata_common_async_failed.load(),"async failure");
    };
    auto name=q.get_device().get_info<sycl::info::device::name>();
    require(name.find("B570")!=std::string::npos && q.get_backend()==sycl::backend::ext_oneapi_level_zero,"device");
    std::printf("%s order %d\n",name.c_str(),order);
    {
    constexpr int blob=plane*3, matrix=512*2048;
    std::vector<uint8_t> packed(blob*count);
    std::ifstream file(argv[2],std::ios::binary);
    constexpr int64_t start[]={13881115136LL,14035329536LL,13729006080LL};
    for(int i=0;i<count;++i) for(int part=0;part<3;++part) {
        file.seekg(start[part]+int64_t(i)*plane);
        file.read(reinterpret_cast<char*>(packed.data()+i*blob+part*plane),plane);
        require(bool(file),"trunk read");
    }
    Buffer<uint8_t> weights(q,packed.size());
    Buffer<uint16_t> x(q,8*count*2048), a(q,2*count*matrix), b(q,count*matrix), h(q,8*count*512);
    Buffer<float> gu(q,8*count*1024), y(q,8*count*2048);
    std::mt19937 rng(5600);
    std::vector<sycl::half> input(x.size);
    for(auto& v:input) v=float(int(rng()%4097)-2048)/2048.f;
    q.memcpy(weights.data,packed.data(),packed.size());
    q.memcpy(x.data,input.data(),input.size()*2);
    drain();
    prefill::Gemm gemm;
    std::string err;
    require(gemm.init_external(&q,nullptr,0,nullptr,0,err),"gemm");
    auto native_dq=[&](int i,int slot) {
        auto p=weights.data+i*blob;
        kernels::iq_dequant_expert_f16(12,12,p,p+plane,p+plane*2,512,2048,
            a.data+slot*2*matrix,b.data+slot*matrix,&q,nullptr);
    };
    auto bank=[&](int n) { bank_prefill::expand(q,weights.data,a.data,b.data,n); };
    for(int i=0;i<count;++i) native_dq(i,i);
    drain();
    {
        auto ref_a=a.get(), ref_b=b.get();
        q.memset(a.data,255,a.size*2);
        q.memset(b.data,255,b.size*2);
        bank(count);
        drain();
        require(ref_a==a.get() && ref_b==b.get(),"expansion bits");
    }
    auto chain=[&](int mode,int rows) {
        if(mode>=7) bank(count);
        if(mode>=8) {
            for(int i=0;i<count;++i)
                gemm.f16(x.data+i*rows*2048,a.data+i*2*matrix,gu.data+i*rows*1024,rows,1024,2048);
            if(mode==9) prefill::swiglu_interleaved(gu.data,h.data,count*rows,&q);
            else for(int i=0;i<count;++i)
                prefill::swiglu_interleaved(gu.data+i*rows*1024,h.data+i*rows*512,rows,&q);
            for(int i=0;i<count;++i)
                gemm.f16(h.data+i*rows*512,b.data+i*matrix,y.data+i*rows*2048,rows,2048,512);
            return;
        }
        for(int i=0;i<count;++i) {
            auto p=weights.data+i*blob;
            int slot=mode>=6?i:i%2;
            auto u=a.data+slot*2*matrix;
            auto d=b.data+slot*matrix;
            auto in=x.data+i*rows*2048;
            auto gate=gu.data+i*rows*1024;
            auto act=h.data+i*rows*512;
            auto out=y.data+i*rows*2048;
            if(mode==5 || mode==6) bank_prefill::expand(q,p,u,d,1);
            else if(mode<4) native_dq(i,slot);
            if(mode==1 || mode==3 || mode==4) dispatch<true>(q,p,in,gate,rows);
            else gemm.f16(in,u,gate,rows,1024,2048);
            prefill::swiglu_interleaved(gate,act,rows,&q);
            if(mode>=2 && mode<=4) dispatch<false>(q,p,act,out,rows);
            else gemm.f16(act,d,out,rows,2048,512);
        }
    };
    auto poison=[&]{
        q.memset(gu.data,255,gu.size*4);
        q.memset(y.data,255,y.size*4);
        q.memset(h.data,255,h.size*2);
    };
    auto t0=Clock::now();
    for(int i=0;i<1000;++i) (void)Clock::now();
    require(Clock::now()-t0<std::chrono::milliseconds(1),"clock overhead");
    for(int rows=1;rows<=7;++rows) {
        poison();chain(0,rows);drain();
        auto rg=gu.get(); auto rh=h.get(); auto ry=y.get();
        auto verify=[&](int mode) {
            auto u=error(rg,gu.get(),rows,1024,count);
            auto v=error(rh,h.get(),rows,512,count);
            auto w=error(ry,y.get(),rows,2048,count);
            std::printf("error %d %d %.8g %.8g %.8g\n",rows,mode,u,v,w);
            if(mode==0 || mode>=5) {
                auto same=[&](const auto& first,const auto& second,int size) {
                    return std::memcmp(first.data(),second.data(),rows*count*size*sizeof(first[0]))==0;
                };
                require(same(rg,gu.get(),1024) && same(rh,h.get(),512) && same(ry,y.get(),2048),"bit parity");
            }
            require(u<=0.0001 && v<=0.001 && w<=0.002,"precision");
        };
        for(int mode : {0,4,5,6,7,8,9}) {poison();chain(mode,rows);drain();verify(mode);}
        if(order<0 || !(rows==1 || rows==4 || rows==7)) continue;
        constexpr int modes[]={0,4,5,6,7,8,9};
        for(int j=0;j<28;++j) {
            int index=j%14;
            if(index>=7) index=13-index;
            int mode=modes[order?6-index:index];
            auto start=Clock::now();
            for(int i=0;i<32;++i) chain(mode,rows);
            drain();
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            require(us>=1000,"short batch");
            std::printf("time %d %d %.4f\n",rows,mode,us/(32*count));
            verify(mode);
        }
    }
    require(weights.get()==packed,"weight change");
    auto original=x.get();
    require(std::memcmp(input.data(),original.data(),x.size*2)==0,"input change");
    (void)a.get();(void)b.get();
    drain();
    }
    drain();
    dpct::get_current_device().destroy_queue(worker);
    std::puts("PASS");
} catch(const std::exception& e) {
    std::fprintf(stderr,"error: %s\n",e.what());
    return 1;
}
