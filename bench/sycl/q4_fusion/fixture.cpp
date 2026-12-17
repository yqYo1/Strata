// Decode-only fixture. The host planner gives each routed row a unique owner.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using V = sycl::float4;
constexpr int layers = 40;
constexpr int width = 2048, cols = width / 4, max_tokens = 8;

inline void decode_direct(sycl::nd_item<3> it, const V *host, const V *gpu,
                          const int *rows, const int *count, const float *weight,
                          const V *shared, V *output) {
    const int token = it.get_group(1);
    const int col = it.get_group(2) * 128 + it.get_local_id(2);
    const auto sg = it.get_sub_group();
    unsigned mask = 0;
    for (int i = sg.get_local_linear_id(); i < *count; i += sg.get_local_linear_range()) {
        unsigned rank = unsigned(rows[i] - token * KU);
        if (rank < KU) mask |= 1u << rank;
    }
    mask = sycl::reduce_over_group(sg, mask, sycl::bit_or<unsigned>());
    V sum(0.f);
#pragma unroll
    for (int r = 0; r < KU; ++r) {
        const int row = token * KU + r;
        const int pos = row * cols + col;
        const V p = (mask & (1u << r)) ? V(0.f) + gpu[pos] : strata::load_mapped_float4(host + pos);
        if (r == 0) sum = p * weight[row];
        else sum = sycl::fma(p, V(weight[row]), sum);
    }
    output[token * cols + col] = sum + shared[token * cols + col];
}

int main(int argc, char **argv) {
    const bool check = argc == 2 && std::strcmp(argv[1], "check") == 0;
    static_assert(KU == 8);
    constexpr int capacity = max_tokens * KU, size = capacity * width;
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list e) {
        for (auto &ex : e) std::rethrow_exception(ex);
    }, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::info::device::name>().find("B570") == std::string::npos) return 2;
    auto host = sycl::malloc_host<float>(size, q);
    auto gpu = sycl::malloc_device<float>(size, q);
    auto parts = sycl::malloc_device<float>(size, q);
    auto shared = sycl::malloc_device<float>(size / KU, q);
    auto outputs = sycl::malloc_device<float>(layers * size / KU, q);
    auto weight = sycl::malloc_device<float>(capacity, q);
    auto ids = sycl::malloc_device<int>(capacity + 1, q);
    if (!host || !gpu || !parts || !shared || !outputs || !weight || !ids) return 3;
    std::mt19937 rng(6819);
    auto sample = [&]() { return (int(rng() % 200001) - 100000) / 90073.f; };
    std::vector<float> data(size), sh(size/KU), weights(capacity), ref(size/KU), got(layers*size/KU);
    int map[capacity + 1];
    for (int n : {2, 5, 7, 8}) {
        const int rows = n * KU;
        auto submit = [&](char arm, float *output) {
            auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
            sycl::nd_range<3> reduce({1, size_t(n), cols}, {1, 1, 128});
            if (arm == 'C') {
                q.parallel_for(reduce, props, [=](sycl::nd_item<3> it) {
                    decode_direct(it, (const V*)host, (const V*)gpu, ids, ids+capacity,
                                  weight, (const V*)shared, (V*)output);
                });
                return;
            }
            sycl::nd_range<3> copy({1, 1, size_t(rows)*128}, {1, 1, 128});
            if (arm == 'A') {
                q.parallel_for(copy, props, [=](sycl::nd_item<3>) {
                    copy_rows_from_mapped_kernel((V*)parts, (const V*)host, cols, ids, ids+capacity);
                });
                q.parallel_for(sycl::nd_range<3>({1, size_t(rows), width}, {1, 1, 256}), props,
                               [=](sycl::nd_item<3>) {
                    add_hits_kernel(parts, gpu, ids, ids+capacity, width);
                });
            } else {
                q.parallel_for(copy, props, [=](sycl::nd_item<3>) {
                    merge_decode_rows((const V*)gpu, (V*)parts, (const V*)host, cols, ids, ids+capacity);
                });
            }
            q.parallel_for(reduce, props, [=](sycl::nd_item<3>) {
                combine_k10_vec4((const V*)parts, weight, (const V*)shared, (V*)output, cols);
            });
        };
        // Match verify.cpp's in-order graph capture. Keep allocations alive
        // across replay and vary contents between otherwise identical graphs.
        namespace sx = sycl::ext::oneapi::experimental;
        std::vector<sx::command_graph<sx::graph_state::executable>> graphs;
        for (char arm : {'A','B','C'}) {
            sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
            g.begin_recording(q);
            for (int layer = 0; layer < layers; ++layer) submit(arm, outputs + layer*n*width);
            g.end_recording(q);
            graphs.push_back(g.finalize());
        }
        auto replay = [&](char arm) { q.ext_oneapi_graph(graphs.at(arm-'A')); };
        for (int hits : {0, 1, rows/2, rows*3/4, (rows*11+7)/14, rows-1, rows}) {
            if (!check && (n < 7 || hits != (rows*11+7)/14)) continue;
            std::iota(map, map+rows, 0);
            std::shuffle(map, map+rows, rng);
            std::fill(map+rows, map+capacity, -1);
            map[capacity] = hits;
            std::generate_n(weights.begin(), rows, sample);
            std::generate_n(sh.begin(), n*width, sample);
            for (int j = 0; j < rows; ++j) {
                const int r = map[j];
                for (int i = 0; i < width; ++i) {
                    const float x = i == 0 ? -0.f : sample();
                    host[r*width+i] = j < hits ? NAN : x;
                    data[r*width+i] = j < hits ? x : NAN;
                }
            }
            for (int i = 0; i < n*width; ++i) {
                const int base = (i/width)*KU;
                float acc = 0;
                for (int r = base; r < base+KU; ++r) {
                    const int p = r*width+i%width;
                    const float x = std::isnan(host[p]) ? 0.f + data[p] : host[p];
                    acc = r == base ? x*weights[r] : std::fma(x, weights[r], acc);
                }
                if (i%width == 0) sh[i] = -0.f;
                ref[i] = acc + sh[i];
            }
            q.memcpy(ids, map, sizeof(map));
            q.memcpy(gpu, data.data(), rows*width*sizeof(float));
            q.memcpy(shared, sh.data(), n*width*sizeof(float));
            q.memcpy(weight, weights.data(), rows*sizeof(float));
            for (char arm : {'A','B','C'}) {
                q.memset(outputs, 0xff, layers*n*width*sizeof(float));
                replay(arm);
                q.memcpy(got.data(), outputs, layers*n*width*sizeof(float));
                q.wait_and_throw();
                for (int i = 0; i < layers*n*width; ++i) {
                    const float expected = ref[i % (n*width)];
                    if (std::memcmp(&got[i], &expected, sizeof(float))) {
                        std::printf("mismatch %c %d %d %d %a %a\n", arm,n,hits,i,got[i],expected);
                        return 4;
                    }
                }
            }
            if (check) continue;
            using Clock = std::chrono::steady_clock;
            static_assert(Clock::period::num * 1000000 < Clock::period::den);
            constexpr int reps = 64;
            for (char arm : std::string("ABCCBABCAACBCABBAC")) {
                for (int i = 0; i < 4; ++i) replay(arm);
                q.wait_and_throw();
                auto start = Clock::now();
                for (int i = 0; i < reps; ++i) replay(arm);
                q.wait_and_throw();
                double us = std::chrono::duration<double,std::micro>(Clock::now()-start).count()/(reps*layers);
                std::printf("%d %d %c %.5f\n", n,hits,arm,us);
            }
        }
    }
    for (auto p : {host, gpu, parts, shared, outputs, weight}) sycl::free(p,q);
    sycl::free(ids,q);
    std::puts("parity passed");
}
