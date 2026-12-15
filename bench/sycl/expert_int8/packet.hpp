// Included after the prefill tile definitions. All inputs come from the
// verified encoder through stdin. The fixture never becomes a model file.
template<class T>
std::vector<T> read_values(int n) {
    std::vector<T> v(n);
    if (std::fread(v.data(),sizeof(T),v.size(),stdin)!=v.size())
        throw std::runtime_error("short packet");
    return v;
}

void common_packet_parity(sycl::queue &q) {
    constexpr int n=512,k=2048,m=32;
    auto packed=read_values<U>(n*k/8);
    auto gains=read_values<uint16_t>(n*k/32);
    auto unit=read_values<float>(n);
    auto input=read_values<float>(m*k);
    auto step=read_values<float>(m);
    auto a=read_values<int8_t>(m*k);
    auto expected=read_values<I>(m*n);
    auto target=read_values<float>(m*n);
    if(std::fgetc(stdin)!=EOF) throw std::runtime_error("extra packet");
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
    for(int i=0;i<m;i+=8)
        common_compare_cpu(n,k,packed.data(),gains.data(),x.data()+i*k/4,unit.data(),step.data()+i,
                           out.data()+i*n,raw.data()+i*n);
    if(raw!=expected || std::memcmp(out.data(),target.data(),m*n*4))
        throw std::runtime_error("host packet dot");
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
    prefill<Group,true,4>(q,p,n,k,1,4);
    q.memcpy(out.data(),p.out,out.size()*4).wait_and_throw();
    q.memcpy(raw.data(),p.raw,raw.size()*4).wait_and_throw();
    for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
        int t=i*n+j, b=(i/8*n/16+j/16)*128+i%8*16+j%16;
        if(raw[b]!=expected[t] || std::memcmp(&out[b],&target[t],4))
            throw std::runtime_error("device packet dot");
    }
    for(void *v:std::array<void*,8>{p.codes,p.gain,p.scale,p.x,p.step,p.out,p.raw,src}) sycl::free(v,q);
    std::puts("up packet 65536 codes 32 scales 16384 sums and outputs exact");
}
