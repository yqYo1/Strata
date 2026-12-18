// Validate native row-v1 boundaries and one complete CPU expert job per endpoint.
#include "../../../include/strata/sycl/qwen4_row_decode.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace strata::sycl_backend::qwen4_row;
namespace fs = std::filesystem;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("row-v1 validation failed");
}
template<class F> static void rejected(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::out_of_range&) { return; }
    throw std::runtime_error("invalid row-v1 input accepted");
}

void validate_gpu(int,int,int,int,const uint8_t* const*,const int*,const int*,const int*,
                  const float*,const float*,const float*,const int8_t*,const float*,int=-1);

static void validate_plan(std::span<const uint8_t> bytes,int layer,std::span<const float> signs,
                          int batch,int groups,bool irregular,int order=-1) {
    std::vector<float> x(batch*2048),out(64*2048,-12345.f);
    uint32_t seed=523+layer;
    for(auto& f:x) {
        seed=seed*1664525u+1013904223u;
        f=(int(seed>>16)-32768)*0x1p-16f;
    }
    const uint8_t* records[64]{};
    int start[65]{},tok[64]{},dst[64]{};
    int8_t codes[64*512];
    float steps[64];
    decode::Workspace work;
    bool paired=batch==2 && groups==3 && !irregular;
    decode::Input<2> prepared;
    if(paired) decode::prepare(prepared,layer,signs,x,work);
    int j=0;
    for(int e=0;e<groups;++e) {
        auto record=Layout::expert(bytes,layer,(97+53*e)%256);
        records[e]=record.data();
        if(paired) {
            std::array<float,4096> result;
            decode::prepared_expert(record,layer,signs,prepared,result,work);
            for(int m=0;m<2;++m,++j) {
                tok[j]=m;
                dst[j]=8*m+7-e;
                std::memcpy(out.data()+dst[j]*2048,result.data()+m*2048,2048*sizeof(float));
                std::memcpy(codes+j*512,work.a+m*512,512);
                steps[j]=work.step[m];
            }
            start[e+1]=j;
            continue;
        }
        int width=irregular?e+1:(groups==64?1:batch);
        for(int m=0;m<width;++m,++j) {
            tok[j]=groups==64?e/8:(3*m+e)%batch;
            dst[j]=8*tok[j]+7-e%8;
            decode::expert<1>(record,layer,signs,std::span(x).subspan(tok[j]*2048,2048),
                              std::span(out).subspan(dst[j]*2048,2048),work);
            std::memcpy(codes+j*512,work.a,512);
            steps[j]=work.step[0];
        }
        start[e+1]=j;
    }
    if(order>=0)
        return validate_gpu(layer,batch,groups,groups,records,start,tok,dst,signs.data(),
                            x.data(),out.data(),codes,steps,order);
    for(int split:{0,groups*3/8,groups})
        validate_gpu(layer,batch,groups,split,records,start,tok,dst,signs.data(),
                     x.data(),out.data(),codes,steps);
}

static void validate_job(std::span<const uint8_t> bytes, int layer,
                         std::span<const float> signs, int expert) {
    auto record=Layout::expert(bytes,layer,expert);
    auto end=Layout::projection(record,layer,2);
    check(reinterpret_cast<const uint8_t*>(end.unit+2048)==record.data()+record.size());
    check(end.bits==(layer<5?4:6));
    if (expert!=0 && expert!=255) return;
    std::array<float,4*2048> x, one, four;
    uint32_t seed=1+layer*256+expert;
    for(auto& f:x) {
        seed^=seed<<13;
        seed^=seed>>17;
        seed^=seed<<5;
        f=(int(seed%65536)-32768)*0x1p-16f;
    }
    decode::Workspace work;
    decode::expert<4>(record,layer,signs,x,four,work);
    const uint8_t* ptr=record.data();
    int start[]={0,4}, tok[]={0,1,2,3}, dst[]={0,8,16,24};
    std::vector<float> out(64*2048,-12345.f);
    for(int m=0;m<4;++m) std::memcpy(out.data()+2048*dst[m],four.data()+2048*m,8192);
    validate_gpu(layer,4,1,1,&ptr,start,tok,dst,signs.data(),x.data(),out.data(),work.a,work.step);
    for(int r=0;r<4;++r)
        decode::expert<1>(record,layer,signs,std::span(x).subspan(r*2048,2048),
                          std::span(one).subspan(r*2048,2048),work);
    check(std::memcmp(one.data(),four.data(),sizeof(one))==0);
    double energy=0;
    for(auto f:one) energy+=double(f)*f;
    check(std::isfinite(energy) && energy>0);

    // Independent scalar reference on the last row of the down projection.
    for(int r=0;r<2048;++r) {
        int64_t dot=0;
        for(int i=0;i<512;++i) {
            int strip=r/16*16+i/32, lane=r%16, j=i%32;
            int q=(end.low[64*strip+16*(j/8)+lane]>>(4*(j%8)))&15;
            int tag=end.tags[16*strip+lane], shift=((tag&7)^4)-4;
            if(layer>=5) {
                int h=(end.high[32*strip+16*(j/16)+lane]>>(2*(j%16)))&3;
                q+=16*(h>=2?h-4:h);
                q=2*q+1-4*shift;
            } else q=2*q-15-shift;
            dot+=int64_t(q)*(tag>>3)*work.a[i];
        }
        check(dot==work.dot[r]);
        int h=end.unit[r];
        check(h>=1024 && h<31744);
        float unit=std::ldexp(float(1024+(h&1023)),(h>>10)-25);
        float ref=(float(dot)*unit)*work.step[0];
        check(std::bit_cast<uint32_t>(ref)==std::bit_cast<uint32_t>(one[3*2048+r]));
    }
}

void check_combine(int,int,int,int,const uint8_t*,const float*,const float*,const float*,const float*);

// Split each of eight expert pairs into complementary token subsets.
// Rotating the router slot per token breaks any link to group order.
#include "concurrent.hpp"

static void mixed(std::span<const uint8_t> file,int layer,std::span<const float> signs,
                  int batch,int cpu,int order,std::istream* trace=nullptr,Pool* pool=nullptr,int frame=0) {
    constexpr int n=2048;
    std::vector<float> x(batch*n), shared(batch*n), weights(batch*8), oracle(batch*n);
    std::vector<float> device(64*n,-12345.f), host(batch*8*n,NAN), exact(batch*8*n,NAN);
    uint32_t seed=913+layer;
    auto random=[&] {
        seed=seed*1664525u+1013904223u;
        return float(seed>>16)*0x1p-16f;
    };
    for(auto& v:x) v=random()-.5f;
    for(auto& v:shared) v=(random()-.5f)*.01f;
    for(int t=0;t<batch;++t) {
        float total=0;
        for(int k=0;k<8;++k) total+=(weights[8*t+k]=random()+.001f);
        for(int k=0;k<8;++k) weights[8*t+k]/=total;
    }
    int32_t res[256],ids[64];
    if(trace) {
        trace->read(reinterpret_cast<char*>(res),sizeof(res));
        trace->read(reinterpret_cast<char*>(ids),batch*8*sizeof(int32_t));
        trace->read(reinterpret_cast<char*>(weights.data()),weights.size()*sizeof(float));
        trace->read(reinterpret_cast<char*>(x.data()),x.size()*sizeof(float));
        check(trace->good());
    }
    int start[65]{},tok[64]{},dst[64]{},groups=0,hits=0;
    const uint8_t* records[64]{};
    int8_t codes[64*512];
    float steps[64];
    uint8_t mask[8]{},seen[8]{};
    decode::Workspace work;
    for(int e=0;e<(trace?256:16);++e) {
        auto record=Layout::expert(file,layer,trace?e:(53*e+97)%256);
        bool on_cpu=trace?((res[e]<0)!=(cpu==1)):e%8<cpu;
        int rows[8], slots[8], count=0;
        for(int t=0;t<batch;++t) {
            int k=(e+3*t)%8;
            if(trace) {
                for(k=0;k<8 && ids[8*t+k]!=e;++k) {}
                if(k==8) continue;
            } else if((t<=e%8)!=(e<8)) continue;
            int slot=8*t+k;
            check(!(seen[t]&(1<<k)));
            seen[t]|=1<<k;
            rows[count]=t;
            slots[count++]=slot;
            auto ref=std::span(exact).subspan(slot*n,n);
            decode::expert<1>(record,layer,signs,std::span(x).subspan(t*n,n),ref,work);
            if(on_cpu) {
                mask[t]|=1<<k;
                std::memcpy(host.data()+slot*n,ref.data(),n*sizeof(float));
            } else {
                tok[hits]=t;
                dst[hits]=slot;
                std::memcpy(device.data()+slot*n,ref.data(),n*sizeof(float));
                std::memcpy(codes+hits*512,work.a,512);
                steps[hits++]=work.step[0];
            }
        }
        if(!count) continue;
        if(!on_cpu) {
            records[groups]=record.data();
            start[++groups]=hits;
        } else for(int j=0;j+1<count;j+=2) {
            std::array<float,2*n> gathered;
            for(int m=0;m<2;++m)
                std::memcpy(gathered.data()+m*n,x.data()+rows[j+m]*n,n*sizeof(float));
            decode::Input<2> a;
            decode::prepare(a,layer,signs,gathered,work);
            std::array<float,2*n> result;
            decode::prepared_expert(record,layer,signs,a,result,work);
            for(int m=0;m<2;++m) {
                auto offset=slots[j+m]*n;
                check(!std::memcmp(result.data()+m*n,exact.data()+offset,n*sizeof(float)));
                std::memcpy(host.data()+offset,result.data()+m*n,n*sizeof(float));
            }
        }
    }
    if(!trace) check(hits==batch*(8-cpu));
    for(int t=0;t<batch;++t) {
        check(seen[t]==255);
        for(int i=0;i<n;++i) {
            float sum=0;
            double ref=shared[t*n+i],abs_sum=std::abs(ref);
            for(int k=0;k<8;++k) {
                int j=8*t+k;
                float v=exact[j*n+i], w=weights[j];
                sum=k ? std::fma(v,w,sum) : v*w;
                double p=double(v)*w;
                ref+=p;
                abs_sum+=std::abs(p);
            }
            oracle[t*n+i]=sum+shared[t*n+i];
            check(std::isfinite(ref) && std::abs(oracle[t*n+i]-ref)<=6.e-7*abs_sum+1.e-37);
        }
    }
    validate_gpu(layer,batch,groups,groups/2,records,start,tok,dst,signs.data(),
                 x.data(),device.data(),codes,steps);
    check_combine(layer,batch,cpu,pool?-1:order,mask,host.data(),weights.data(),shared.data(),oracle.data());
    if(pool) {
        retain_frame(frame,layer,batch,groups,records,start,tok,dst,x.data(),weights.data(),
                     shared.data(),mask);
        auto& f=pool->frames.emplace_back();
#ifdef ROW_NATIVE
        f.weights=weights;
        f.shared=shared;
#endif
        f.layer=layer;
        f.batch=batch;
        std::memcpy(f.ids,ids,batch*8*sizeof(int));
        std::memcpy(f.res,res,sizeof(res));
        f.input=std::move(x);
        f.exact=std::move(exact);
        f.gpu=std::move(device);
        f.expected=std::move(oracle);
    }
}

int main(int argc,char** argv) try {
    if(argc!=3 && argc!=4) return 2;
    int order=std::stoi(argv[2]);
    fs::path base(argv[1]);
    std::ifstream header(base/"native_experts.txt");
    std::string text((std::istreambuf_iterator<char>(header)),{});
    std::ifstream file(base/"row-signs.bin",std::ios::binary);
    std::vector<float> signs(Layout::sign_count);
    check(bool(file.read(reinterpret_cast<char*>(signs.data()),signs.size()*sizeof(float))));
    check(file.peek()==EOF);
    auto size=fs::file_size(base/"experts.bin");
    auto validate=[&](const std::string& body,size_t length) {
        std::istringstream input(body);
        Layout::validate(input,length,signs);
    };
    validate(text,size);
    rejected([&]{validate(text,size-1);});
    rejected([&]{validate(text+"0\n",size);});
    rejected([&]{validate(text.substr(0,text.size()/2),size);});
    auto malformed=text;
    malformed.at(malformed.find("\n0 0 ")+3)='1';
    rejected([&]{validate(malformed,size);});
    auto old=signs.back();
    signs.back()=0;
    rejected([&]{validate(text,size);});
    signs.back()=old;
    int fd=open((base/"experts.bin").c_str(),O_RDONLY);
    check(fd>=0);
    void* p=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
    check(close(fd)==0 && p!=MAP_FAILED);
    std::span<const uint8_t> bytes(static_cast<const uint8_t*>(p),size);
    rejected([&]{Layout::expert(bytes,-1,0);});
    rejected([&]{Layout::expert(bytes,40,0);});
    rejected([&]{Layout::expert(bytes,0,256);});
    rejected([&]{Layout::projection(bytes.first(Layout::stride(0)),0,3);});
    rejected([&]{Layout::projection(bytes.subspan(1,Layout::stride(0)),0,0);});
    if(argc==4) {
        if(order==6 || order==7) {
            Pool pool;
            std::ifstream routes(argv[3],std::ios::binary);
            int tokens=0;
            for(int frame=0;frame<480;++frame) {
                int32_t shape[2];
                routes.read(reinterpret_cast<char*>(shape),sizeof(shape));
                check(routes.good() && shape[0]==frame%40 && shape[1]>0 && shape[1]<=8);
                if(frame%40==0) tokens+=shape[1];
                mixed(bytes,shape[0],signs,shape[1],0,order,&routes,&pool,frame);
            }
            check(tokens==46 && routes.peek()==EOF);
#ifdef ROW_NATIVE
            pool.prepare_native(base.parent_path()/"strata-v0229");
#endif
            pool.sweep(bytes,signs,order-6);
            for(int m=0;m<4;++m) {
                auto t=pool.totals[m]+(order-6)*2;
                std::printf("concurrent %d %.6f %.6f\n",m,t[0],t[1]);
            }
            check(munmap(p,size)==0);
            std::puts("PASS");
            return 0;
        }
        check(order<0);
        for(int inverse:{0,1}) {
            std::ifstream routes(argv[3],std::ios::binary);
            int frames=0, tokens=0;
            while(routes.peek()!=EOF) {
                int32_t shape[2];
                routes.read(reinterpret_cast<char*>(shape),sizeof(shape));
                check(routes.good() && shape[0]==frames%40 && shape[1]>0 && shape[1]<=8);
                if(frames%40==0) tokens+=shape[1];
                mixed(bytes,shape[0],signs,shape[1],inverse,-1,&routes);
                ++frames;
            }
            check(frames>0 && frames%40==0 && routes.eof());
            std::printf("replay %d %d %d\n",inverse,frames,tokens);
        }
        check(munmap(p,size)==0);
        std::puts("PASS");
        return 0;
    }
    if(order>=3) {
        for(int batch:{1,2,8}) for(int cpu:{0,1,2,4,8})
            mixed(bytes,5,signs,batch,cpu,order-3);
        check(munmap(p,size)==0);
        std::puts("PASS");
        return 0;
    }
    if(order>=0) {
        for(int l:{0,5}) {
            validate_plan(bytes,l,signs,8,8,true,order);
            validate_plan(bytes,l,signs,8,8,false,order);
            validate_plan(bytes,l,signs,8,64,false,order);
            validate_plan(bytes,l,signs,1,8,false,order);
        }
        check(munmap(p,size)==0);
        std::puts("PASS");
        return 0;
    }
    for(int l=0;l<40;++l)
        for(int i=0;i<256;++i) validate_job(bytes,l,signs,i);
    for(int l=0;l<40;++l) for(int cpu:{0,1,2,4,8})
        mixed(bytes,l,signs,8,cpu,-1);
    for(int b=1;b<=7;++b) for(int cpu=0;cpu<=8;++cpu)
        mixed(bytes,5,signs,b,cpu,-1);
    for(int l=0;l<40;++l) validate_plan(bytes,l,signs,2,3,false);
    for(int l:{0,5,39}) {
        validate_plan(bytes,l,signs,8,8,true);
        validate_plan(bytes,l,signs,8,8,false);
        validate_plan(bytes,l,signs,8,64,false);
        validate_plan(bytes,l,signs,1,8,false);
        validate_plan(bytes,l,signs,8,0,false);
    }
    check(munmap(p,size)==0);
    std::puts("PASS 10240 records 80 jobs 655360 outputs 163840 scalar 10 rejects 165 plans 2268 hits 263 mixes");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
