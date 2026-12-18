// Read the offline evaluator's reference and independently decode every strip.
struct Packet {
    std::ifstream file;
    explicit Packet(const char* path) : file(path,std::ios::binary) {
        if(!file) throw std::runtime_error("packet open");
    }
    template<class T> void read(Vec<T>& values) {
        if(!file.read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(T)))
            throw std::runtime_error("short packet");
    }
    template<class T> void equal(const Vec<T>& values,const char* stage) {
        Vec<T> ref(values.size());
        read(ref);
        for(size_t i=0;i<ref.size();++i) {
            if(std::memcmp(&ref[i],&values[i],sizeof(T))) {
                std::fprintf(stderr,"%s %zu expected %.12g got %.12g\n",stage,i,double(ref[i]),double(values[i]));
                throw std::runtime_error("offline reference mismatch");
            }
        }
    }
    void end() {
        if(file.peek()!=std::char_traits<char>::eof() || file.bad())
            throw std::runtime_error("packet end");
    }
};

#include "handoff.hpp"
void decode_handoff(int,const float*,const float*,float*);

struct Handoff {
    Vec<float> gate,up;
    int changed=0,changed_a=0,changed_step=0,changed_out=0;
    double cpu_max=0,offline_max=0,err=0,energy=0;
    void activate(sycl::queue& q,Vec<float>& input) {
        if(gate.size()!=input.size() || up.size()!=input.size())
            throw std::runtime_error("handoff size");
        for(float g:gate) if(!(std::abs(g)<80.f)) throw std::runtime_error("gate range");
        Vec<float> local(input.size());
        decode_handoff(int(input.size()),gate.data(),up.data(),local.data());
        Arena mem{q};
        auto g=mem.upload(gate,1),u=mem.upload(up,1);
        auto y=mem.upload(Vec<float>(input.size(),NAN),1);
        q.parallel_for(sycl::range<1>(input.size()),[=](sycl::id<1> i){
            y[i]=row_swiglu(g[i],u[i]);
        });
        mem.verify(y,local,1);
        for(size_t i=0;i<input.size();++i) {
            double ref=double(gate[i])/(1.+std::exp(-double(gate[i])))*double(up[i]);
            double denom=std::max(1.e-7,std::abs(ref));
            if(!std::isfinite(local[i])) throw std::runtime_error("nonfinite handoff");
            cpu_max=std::max(cpu_max,std::abs(local[i]-ref)/denom);
            offline_max=std::max(offline_max,std::abs(input[i]-ref)/denom);
            changed+=std::bit_cast<U>(input[i])!=std::bit_cast<U>(local[i]);
        }
        if(cpu_max>5.e-7 || offline_max>5.e-7) throw std::runtime_error("activation error");
        input.swap(local);
    }
    void report() const {
        double rel=std::sqrt(err/energy);
        std::printf("handoff %d %d %d %d %.9g %.9g %.9g\n",changed,changed_a,changed_step,
                    changed_out,cpu_max,offline_max,rel);
        if(!(rel<=1.e-3)) throw std::runtime_error("down drift");
    }
};
