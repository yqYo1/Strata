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
        auto r=w+expert*stride+(stride-rows*D)+(i%n)*(D/4);
        float v=partial<D,true,true,true,true,true,true>(r,hx[id],lane);
        for(int d=8;d;d/=2) v+=sycl::permute_group_by_xor(sg,v,d);
        if(!lane) y[i]=v;
    });
}

template<int D,int A>
static void down_shared(sycl::queue& q,const Byte* w,int stride,const Hidden* hx,
                        float* y,const Routing* route,int tiles) {
    q.parallel_for(sycl::nd_range<1>(tiles*n*16,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        int i=it.get_global_linear_id()/16;
        Route rt=route->tile[A][i/n];
        auto r=w+rt.expert*stride+(stride-rows*D)+(i%n)*(D/4);
        tile_row<D,1<<A>(r,hx,rt,it.get_sub_group(),y,i%n);
    });
}
template<int D>
static void launch_down(int mode,sycl::queue& q,const Byte* w,int stride,const Hidden* hx,
                        float* y,const Routing* route,const Routing& plan) {
    if(!mode) return down_gpu<D>(q,w,stride,hx,y,route);
    constexpr std::array f={down_shared<D,0>,down_shared<D,1>,down_shared<D,2>,down_shared<D,3>};
    f[mode-1](q,w,stride,hx,y,route,plan.size[mode-1]);
}

template<int D>
static bool check_down(sycl::queue& q,const Byte* w,int stride,const float* z,Hidden* hx,
                       float* y,const Routing* route,const Routing& plan,const Matrix& dn,
                       const float* hidden,std::vector<float>& expected) {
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
    expected=got;
    for(int mode=1;mode<=4;++mode) {
        q.memset(y,255,got.size()*4);
        launch_down<D>(mode,q,w,stride,hx,y,route,plan);
        q.memcpy(got.data(),y,got.size()*4).wait_and_throw();
        for(size_t i=0;i<got.size();++i) if(word(&got[i])!=word(&expected[i])) {
            fprintf(stderr,"down tile mismatch mode %d index %zu got %a expected %a\n",
                    mode,i,got[i],expected[i]);
            return false;
        }
    }
    printf("down %d %d %.9g\n",D,jobs*n,worst);
    return true;
}
