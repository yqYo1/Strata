// Decode only. One subgroup owns one output and reduces 16 partials.
// D denotes bytes per 2048 values, down has 512 values per row.
template<int D>
static void down_gpu(sycl::queue& q,const Byte* w,int stride,const Hidden* hx,
                     float* y,const Routing* route) {
    q.parallel_for(sycl::nd_range<1>(jobs*n*16,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int lane=sg.get_local_linear_id(), i=it.get_global_linear_id()/16;
        int id=i/n,expert=route->single[id].expert;
        auto r=w+expert*stride+rows*(q4+q8)+(i%n)*(D/4);
        float v=partial<D,true,true,true,true,true,true>(r,hx[id],lane);
        for(int d=8;d;d/=2) v+=sycl::permute_group_by_xor(sg,v,d);
        if(!lane) y[i]=v;
    });
}

template<int D>
static bool check_down(sycl::queue& q,const Byte* w,int stride,const float* z,Hidden* hx,
                       float* y,const Routing* route,const Routing& plan,const Matrix& dn,
                       const float* hidden) {
    std::vector<Hidden> x(jobs);
    std::vector<float> got(jobs*n+32);
    prepare_gpu(q,z,hx,jobs);
    q.memcpy(x.data(),hx,x.size()*sizeof(Hidden)).wait_and_throw();
    for(int i=0;i<jobs;++i) {
        Hidden cpu;
        prepare_cpu(hidden+i*rows,cpu);
        for(size_t j=0;j<sizeof(cpu);++j) {
            int a=((const Byte*)&cpu)[j],b=((const Byte*)&x[i])[j];
            if(a!=b) {
                fprintf(stderr,"hidden mismatch job %d byte %zu cpu %d gpu %d\n",i,j,a,b);
                return false;
            }
        }
    }
    q.memset(y,255,got.size()*4);
    down_gpu<D>(q,w,stride,hx,y,route);
    q.memcpy(got.data(),y,got.size()*4).wait_and_throw();
    for(int i=jobs*n;i<jobs*n+32;++i) if(word(&got[i])!=~0u) return false;
    double worst=0;
    for(int i=0;i<jobs*n;++i) {
        int id=i/n;
        const auto& a=x[id];
        auto r=dn.at(plan.single[id].expert)+(i%n)*(D/4);
        float cpu=projection<D>(r,a), lane[16];
        if constexpr(D==q6) {
            static bool first=true;
            if(first) {
                float old=projection<D,true>(r,a);
                fprintf(stderr,"borrow %a corrected %a\n",old,cpu);
                if(old!=-0x1.71d9c8p-1f||cpu!=-0x1.70788ap-1f) return false;
                first=false;
            }
        }
        for(int l=0;l<16;++l) lane[l]=partial<D>(r,a,l);
        for(int step=8;step;step/=2) for(int l=0;l<step;++l) lane[l]+=lane[l+step];
        double ref=0,mag=0;
        for(int j=0;j<rows;++j) {
            double v=value(r,D,j)*a.x[j]*a.scale[j/32];
            ref+=v; mag+=std::abs(v);
        }
        double err=std::abs(ref-got[i]);
        if(!std::isfinite(err)||err>2e-6*mag||word(&cpu)!=word(&got[i])||word(lane)!=word(&cpu)) {
            fprintf(stderr,"down mismatch D%d i%d CPU %a GPU %a replay %a ref %.12g mag %.12g\n",
                    D,i,cpu,got[i],lane[0],ref,mag);
            return false;
        }
        if(mag) worst=std::max(worst,err/mag);
    }
    printf("down %d %d %.9g\n",D,jobs*n,worst);
    return true;
}
