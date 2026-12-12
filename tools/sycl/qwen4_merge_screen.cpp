// Compare the two B launches against one row merge at the same group width.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    static_assert(Clock::period::num * 1000000 < Clock::period::den);
    const bool check = argc == 2 && std::strcmp(argv[1], "check") == 0;
    constexpr int width = 2048, size = 64 * width, reps = 1024;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::info::device::name>().find("B570") == std::string::npos) return 2;
    auto host = sycl::malloc_host<float>(size, q);
    auto hits = sycl::malloc_device<float>(size, q);
    auto out = sycl::malloc_device<float>(size, q);
    auto ids = sycl::malloc_device<int>(65, q);
    if (!host || !hits || !out || !ids) return 3;
    std::mt19937 rng(6097);
    std::vector<float> data(size), ref(size), got(size);
    int map[65];
    auto submit = [&](int rows, bool fused) {
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
        sycl::nd_range<3> range({1, 1, size_t(rows)*128}, {1, 1, 128});
        if (fused) {
            q.parallel_for(range, props, [=](sycl::nd_item<3>) {
                merge_decode_rows((const sycl::float4*)hits, (sycl::float4*)out,
                                  (const sycl::float4*)host, width/4, ids, ids+64);
            });
        } else {
            q.parallel_for(range, props, [=](sycl::nd_item<3>) {
                copy_rows_from_mapped_kernel((sycl::float4*)out, (const sycl::float4*)host, width/4, ids, ids+64);
            });
            sycl::nd_range<3> add({1, size_t(rows), 8*256}, {1, 1, 256});
            q.parallel_for(add, props, [=](sycl::nd_item<3>) {
                add_hits_kernel(out, hits, ids, ids+64, width);
            });
        }
    };
    for (int rows = 8; rows <= 64; rows += 8) {
        for (int count : {0, 1, rows*53/64, rows-1, rows}) {
            std::iota(map, map+64, 0);
            std::shuffle(map, map+rows, rng);
            map[64] = count;
            for (int i = 0; i < size; ++i) {
                host[i] = i%127 ? float(int(rng()%8192)-4096)/32 : -0.f;
                data[i] = i%137 ? float(int(rng()%4096)-2048)/64 : -0.f;
                ref[i] = i < rows*width ? host[i] : 1234.f;
            }
            for (int r=0; r<count; ++r) for (int j=0; j<width; ++j) {
                const int i = map[r]*width+j;
                ref[i] = 0.f + data[i];
            }
            q.memcpy(ids, map, sizeof map);
            q.memcpy(hits, data.data(), size*sizeof(float));
            for (int arm : {0,1}) {
                q.fill(out, 1234.f, size);
                submit(rows, arm);
                q.memcpy(got.data(), out, size*sizeof(float));
                q.wait_and_throw();
                if (std::memcmp(ref.data(), got.data(), size*sizeof(float))) return 4;
            }
            if (check || rows != 64 || count != 53) continue;
            for (int round=0; round<12; ++round) for (int order : {0,1}) {
                int arm = order ^ (round & 1);
                auto start = Clock::now();
                for (int i=0; i<reps; ++i) submit(rows, arm);
                q.wait_and_throw();
                double ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                std::printf("%d %d %.6f\n", round, arm, ms);
                if (ms < 5) return 5;
            }
        }
    }
    sycl::free(ids,q);
    sycl::free(out,q);
    sycl::free(hits,q);
    sycl::free(host,q);
    std::puts("40 shapes passed");
}
