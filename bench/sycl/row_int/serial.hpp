#pragma once
// One submission per slice, one FMA per channel.
template<int lanes>
static void serial(sycl::queue& q,prefill::Group g,const int* tok,const float* w,
                   const float* rows,float* bank) {
    for(int e=0;e<g.count;++e) {
        int start=g.offset[e],n=g.offset[e+1]-start;
        q.parallel_for(sycl::nd_range<1>(n*(2048/lanes),256),[=](sycl::nd_item<1> it) {
            int i=it.get_global_linear_id(),r=start+i/(2048/lanes);
            int d=(i%(2048/lanes))*lanes;
            auto dst=bank+size_t(tok[r])*2048+d;
            sycl::vec<float,lanes> a,x;
            a.load(0,dst);
            x.load(0,rows+size_t(r)*2048+d);
            a=sycl::fma(sycl::vec<float,lanes>(w[r]),x,a);
            a.store(0,dst);
        });
    }
}
