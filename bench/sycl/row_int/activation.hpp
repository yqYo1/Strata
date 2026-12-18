// Component-only activation checks. One writer per butterfly pair.
void decode_prepare(int,const float*,const float*,float,float*,int8_t*,float*);
void decode_finish(int,const I*,const H*,float,float*);

void prepare_device(Arena& mem,Device& d,int k,int count,bool decode,
                    const Vec<float>& input,const Vec<float>& signs,float norm,
                    const Vec<float>& rotated) {
    auto x=mem.upload(input,1),sign=mem.upload(signs,1);
    auto z=mem.upload(Vec<float>(32*k),1);
    auto a=mem.upload(Vec<I>(8*k),count);
    auto sums=mem.upload(Vec<I>(k),count);
    auto steps=mem.upload(Vec<float>(32),count);
    mem.q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float> row(k,h);
        h.parallel_for(sycl::nd_range<1>(32*256,256),[=](sycl::nd_item<1> it) {
            int j=it.get_group_linear_id(),l=it.get_local_linear_id();
            for(int i=l;i<k;i+=256) row[i]=x[j*k+i]*sign[i];
            for(int span=1;span<k;span*=2) {
                it.barrier(sycl::access::fence_space::local_space);
                for(int p=l;p<k/2;p+=256) {
                    int i=p+(p/span)*span;
                    float u=row[i],v=row[i+span];
                    row[i]=u+v;
                    row[i+span]=u-v;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            float peak=0;
            for(int i=l;i<k;i+=256) {
                float v=row[i]*norm;
                z[j*k+i]=v;
                peak=sycl::fmax(peak,sycl::fabs(v));
            }
            peak=sycl::reduce_over_group(it.get_group(),peak,sycl::maximum<float>());
            float delta=peak?sycl::fmax(peak/127.f,1.e-30f):0.f;
            if(!l) steps[j]=delta*0x1p-12f;
            if(l<k/32) {
                int at=(j/8*(k/32)+l)*8+j%8;
                int sum=0;
                for(int w=0;w<8;++w) {
                    U word=0;
                    for(int b=0;b<4;++b) {
                        int i=decode?w/2*8+2*b+w%2:4*w+b;
                        float v=row[32*l+i]*norm;
                        int code=delta?sycl::clamp(int(sycl::rint(v/delta)),-127,127):0;
                        sum+=code;
                        word|=(U(code)&255)<<(8*b);
                    }
                    a[8*at+w]=sycl::bit_cast<I>(word);
                }
                sums[at]=sum;
            }
        });
    });
    mem.verify(z,rotated,1);
    auto compare=[&](auto* dst,const auto* expected,int len) {
        using T=std::remove_pointer_t<decltype(dst)>;
        Vec<T> ref(len);
        mem.q.memcpy(ref.data(),expected,len*4).wait_and_throw();
        for(int c=1;c<count;++c) mem.q.memcpy(dst+c*len,dst,len*4);
        mem.verify(dst,ref,count);
    };
    compare(a,d.a,8*k);
    compare(sums,d.sums,k);
    compare(steps,d.step,32);
    d.a=a;
    d.sums=sums;
    d.step=steps;
}
