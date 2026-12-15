// Included after the prefill tile definitions. All inputs come from the
// verified encoder through stdin. The fixture never becomes a model file.
template<class T>
std::vector<T> read_values(int n) {
    std::vector<T> v(n);
    if (std::fread(v.data(),sizeof(T),v.size(),stdin)!=v.size())
        throw std::runtime_error("short packet");
    return v;
}

void common_packet_cpu(int,const U*,const uint16_t*,const float*,const int8_t*,const float*,
                       const I*,const float*,int);

struct Packet {
    static constexpr int n=512,k=2048,m=32;
    std::vector<U> packed=read_values<U>(n*k/8);
    std::vector<uint16_t> gains=read_values<uint16_t>(n*k/32);
    std::vector<float> unit=read_values<float>(n);
    std::vector<float> input=read_values<float>(m*k);
    std::vector<float> step=read_values<float>(m);
    std::vector<int8_t> a=read_values<int8_t>(m*k);
    std::vector<I> expected=read_values<I>(m*n);
    std::vector<float> target=read_values<float>(m*n);
};

std::vector<U> prefill_metadata(const Packet &f,int mode) {
    std::vector<U> meta(f.gains.size());
    for(size_t b=0;b<meta.size();++b) {
        unsigned state=0;
        for(int u=0;u<4;++u) {
            unsigned g=(f.gains[b]>>(4*u))&15u;
            unsigned add=(mode==1?state:1)*(g/2);
            meta[b]|=(g+16*add)<<(8*u);
            if(b/16%64<62 || u%2) state=g&1;
        }
    }
    return meta;
}

template<bool trace>
void prefill_variant(sycl::queue &q,Tiles p,int arm,int count) {
    auto run=[&]<Mode mode,bool expanded,bool biased>(){
        prefill<mode,trace,4,expanded,biased>(q,p,512,2048,count,4);
    };
    switch(arm) {
        case 0: return run.template operator()<Group,false,false>();
        case 1: return run.template operator()<Path,false,false>();
        case 2: return run.template operator()<Offset,false,false>();
        case 3: return run.template operator()<Path,true,false>();
        case 4: return run.template operator()<Offset,true,false>();
        case 5: return run.template operator()<Path,true,true>();
        case 6: return run.template operator()<Offset,true,true>();
        case 7: return run.template operator()<Path,false,true>();
        case 8: return run.template operator()<Offset,false,true>();
        default: throw std::runtime_error("variant");
    }
}

void common_packet_check(sycl::queue &q, const Packet &b, int mode) {
    constexpr int n=512,k=2048,m=32;
    const auto& [packed,gains,unit,input,step,a,expected,target]=b;
    std::vector<I> x(m*k/4),raw(m*n);
    std::vector<float> out(m*n);
    for(int i=0;i<m;++i) {
        float peak=0;
        for(int j=0;j<k;++j) peak=std::max(peak,std::abs(input[i*k+j]));
        float scale=std::max(peak/127.f,1e-30f);
        if(scale!=step[i]) throw std::runtime_error("host step");
        for(int j=0;j<k;++j) {
            int8_t v=int8_t(std::nearbyint(input[i*k+j]/scale));
            if(v!=a[i*k+j]) throw std::runtime_error("host rounding");
            reinterpret_cast<int8_t*>(x.data())[(i/8)*8*k+(j/32)*256+(i%8)*32+j%32]=v;
        }
    }
    common_packet_cpu(mode,packed.data(),gains.data(),unit.data(),a.data(),step.data(),
                      expected.data(),target.data(),0);
    Tiles p{};
    p.codes=upload(q,packed);
    p.gain=upload(q,gains);
    p.scale=upload(q,unit);
    p.x=upload(q,std::vector<I>(x.size(),0x55555555));
    p.step=upload(q,std::vector<float>(m,-1));
    p.out=upload(q,std::vector<float>(m*n,NAN));
    p.raw=upload(q,std::vector<I>(m*n,INT32_MIN));
    auto src=upload(q,input);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(m*128),sycl::range<1>(128)),
                   [=](sycl::nd_item<1> item) {
        int i=item.get_group(0),lane=item.get_local_id(0);
        float peak=0;
        for(int j=lane;j<k;j+=128) peak=sycl::fmax(peak,sycl::fabs(src[i*k+j]));
        peak=sycl::reduce_over_group(item.get_group(),peak,sycl::maximum<float>());
        float scale=sycl::fmax(peak/127.f,1e-30f);
        if(!lane) p.step[i]=scale;
        for(int j=lane;j<k;j+=128) {
            auto v=int8_t(sycl::rint(src[i*k+j]/scale));
            reinterpret_cast<int8_t*>(p.x)[(i/8)*8*k+(j/32)*256+(i%8)*32+j%32]=v;
        }
    });
    std::vector<float> scales(m);
    std::vector<I> bytes(x.size());
    q.memcpy(scales.data(),p.step,m*4).wait_and_throw();
    q.memcpy(bytes.data(),p.x,m*k).wait_and_throw();
    if(scales!=step || bytes!=x) throw std::runtime_error("device rounding or scale");
    p.bytes=upload(q,prefill_metadata(b,mode));
    for(int arm=mode;arm<9;arm+=mode?2:9) {
        q.memset(p.raw,0x80,raw.size()*4);
        q.memset(p.out,0xff,out.size()*4);
        prefill_variant<true>(q,p,arm,1);
        q.memcpy(out.data(),p.out,out.size()*4).wait_and_throw();
        q.memcpy(raw.data(),p.raw,raw.size()*4).wait_and_throw();
        for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
            int t=i*n+j, b=(i/8*n/16+j/16)*128+i%8*16+j%16;
            if(raw[b]!=expected[t] || std::memcmp(&out[b],&target[t],4))
                throw std::runtime_error("device packet dot");
        }
    }
    sycl::free(p.bytes,q);
    for(void *v:std::array<void*,8>{p.codes,p.gain,p.scale,p.x,p.step,p.out,p.raw,src}) sycl::free(v,q);
    std::printf("up packet %d codes 65536 scales 32 outputs 16384 exact\n",mode);
}

void common_packet_parity(sycl::queue &q,bool smoke,bool reverse) {
    std::array<Packet,3> fixture;
    if(std::fgetc(stdin)!=EOF) throw std::runtime_error("extra packet");
    for(int mode=0;mode<3;++mode) common_packet_check(q,fixture[mode],mode);
    if(smoke) return;
    constexpr int n=512,k=2048,count=16;
    for(int j=0;j<36;++j) {
        int arm=j%18;
        if(arm>=9) arm=17-arm;
        if(reverse) arm=8-arm;
        int mode=arm==0?0:2-arm%2;
        const auto& f=fixture[mode];
        Tiles p{};
        auto repeat=[&](const auto& data) {
            auto all=data;
            for(int i=1;i<count;++i) all.insert(all.end(),data.begin(),data.end());
            return upload(q,all);
        };
        p.codes=repeat(f.packed);
        p.gain=repeat(f.gains);
        p.scale=repeat(f.unit);
        std::vector<I> tiled(32*k/4);
        for(int i=0;i<32;++i) for(int t=0;t<k;++t)
            reinterpret_cast<int8_t*>(tiled.data())[i/8*8*k+t/32*256+i%8*32+t%32]=f.a[i*k+t];
        p.x=repeat(tiled);
        p.step=repeat(f.step);
        p.out=upload(q,std::vector<float>(32*n*count,NAN));
        p.bytes=repeat(prefill_metadata(f,mode));
        auto launch=[&]{ prefill_variant<false>(q,p,arm,count); };
        auto verify=[&] {
            std::vector<float> y(32*n*count);
            q.memcpy(y.data(),p.out,y.size()*4).wait_and_throw();
            for(int t=0;t<count;++t) for(int i=0;i<32;++i) for(int c=0;c<n;++c) {
                int pos=t*32*n+(i/8*n/16+c/16)*128+i%8*16+c%16;
                if(std::memcmp(&y[pos],&f.target[i*n+c],4))
                    throw std::runtime_error("timed GPU packet mismatch");
            }
        };
        launch();
        verify();
        auto start=Clock::now();
        for(int i=0;i<512;++i) launch();
        q.wait_and_throw();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if(us<1000) throw std::runtime_error("short GPU packet");
        verify();
        std::printf("gpu packet 32 %d %.4f\n",arm,us/512);
        sycl::free(p.bytes,q);
        for(void *v:std::array<void*,6>{p.codes,p.gain,p.scale,p.x,p.step,p.out}) sycl::free(v,q);
    }
}
