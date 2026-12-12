// Appended to the pinned production attention translation unit for this screen only.
#include <chrono>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    using namespace strata::kernels;
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    const bool timing = argc == 2 && !std::strcmp(argv[1], "time");
    auto& queue = dpct::get_in_order_queue();
    const auto s = qsa_real_shapes();
    constexpr int cap = 2051, row = 16*256, pages = 8192, guard = 64;
    const size_t stride = qsa_decode_attn_scratch_floats(cap, s);
    if (!queue.is_in_order() || s.n_head != 16 || s.n_head_kv != 2 ||
        s.page_size != 4 || stride != 33*16*258+guard) return 2;
    std::mt19937 rng(5600);
    std::vector<void*> alloc;
    auto upload = [&]<typename T>(const std::vector<T>& data) {
        auto p = sycl::malloc_device<T>(data.size(), queue);
        if (!p) throw std::bad_alloc();
        alloc.push_back(p);
        queue.memcpy(p, data.data(), sizeof(T)*data.size()).wait_and_throw();
        return p;
    };
    std::vector<int> map(pages), ids(8*cap), steps(8*kStepCount);
    for (int i=0;i<pages;++i) map[i]=(i*1777)%pages;
    std::vector<float> query(8*row);
    for (auto& v:query) v = float(int(rng()%2048)-1024)/1024;
    for (int i=0;i<8;++i) {
        steps[i*kStepCount+kStepWidth] = cap-(i%4);
        for (int j=0;j<cap;++j) ids[i*cap+j] = ((j/4*73+i*211)%pages)*4+j%4;
    }
    QsaAttnPools pools;
    pools.nvfp4 = true;
    pools.page_table = upload(map);
    std::vector<int8_t> codes(pages*4*2*128);
    std::vector<uint16_t> scales(pages*4*2*8);
    for (int v=0;v<2;++v) {
        for (auto& x:codes) x=int(rng()%256)-128;
        for (auto& x:scales) x=(32+rng()%16)*257;
        (v?pools.v_q:pools.k_q)=upload(codes);
        (v?pools.v_scale:pools.k_scale)=upload(scales);
    }
    auto q=upload(query);
    auto id=upload(ids), step=upload(steps);
    constexpr float marker=-9999.f;
    std::vector<float> tmp(8*stride+2*guard,marker), y(8*row+2*guard,marker);
    auto scratch=upload(tmp), out=upload(y);
    for (int n:{7,8}) {
        std::vector<float> ref;
        auto run = [&](int candidate,int batch) {
            wide=candidate;
            if (qsa_chunk_down_supported(cap,n,s,&queue)!=(candidate!=0) || !qsa_pools_nvfp4(pools))
                throw std::runtime_error("wrong route");
            queue.fill(scratch,marker,tmp.size());
            queue.fill(out,marker,y.size()).wait_and_throw();
            auto t=Clock::now();
            for (int j=0;j<batch;++j)
                qsa_decode_attn_batch(q,pools,id,step,cap,s,scratch+guard,out+guard,n,&queue);
            queue.wait_and_throw();
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
            queue.memcpy(tmp.data(),scratch,tmp.size()*4);
            queue.memcpy(y.data(),out,y.size()*4).wait_and_throw();
            for (size_t i=0;i<tmp.size();++i)
                if ((i<guard || i>=guard+n*stride || (i-guard)%stride>=stride-guard) && tmp[i]!=marker)
                    throw std::runtime_error("scratch overwrite");
            for (size_t i=0;i<y.size();++i)
                if ((i<guard || i>=guard+n*row) ? y[i]!=marker : (!std::isfinite(y[i]) || y[i]==marker))
                    throw std::runtime_error("invalid output");
            if (ref.empty()) ref=y;
            if (std::memcmp(ref.data(),y.data(),y.size()*4)) throw std::runtime_error("parity");
            if (batch>1) {
                std::printf("%d %d %.6f\n",n,int(wide),ms);
                if (ms<40.) throw std::runtime_error("short batch");
            }
        };
        run(0,1);
        run(1,1);
        run(2,1);
        if (timing) for (int r=0;r<24;++r) {
            for (int i=0;i<3;++i) run((r+((r%6)<3 ? 1 : 2)*i)%3,1024);
        }
        std::printf("pass %d\n",n);
    }
    for (auto p:alloc) sycl::free(p,queue);
}
