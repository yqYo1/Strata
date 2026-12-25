#include "prefill.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace row_hc::prefill;

#include "decode.hpp"
#include <chrono>
#include <ctime>
#include <cmath>

constexpr int matrices = 80;
constexpr int tiles = elements / 512;

template<int T>
void compare(sycl::queue& q, const Tile* src, const std::uint16_t* ref,
             const float* x, float* y) {
    using namespace row_hc::decode;
    constexpr int n = T * 8192;
    Inputs<T> inputs;
    for (int i = 0; i < T; ++i) inputs.row[i] = x + i * 256;
    auto sweep = [&](int mode) {
        for (int i = 0; i < matrices; ++i) {
            if (mode == 3) split_up<T, true>(q, src + i * tiles, nullptr, inputs, y + n * i);
            else if (mode == 2) split_up<T, false>(q, nullptr, ref + i * elements, inputs, y + n * i);
            else if (mode == 1) up<T, true>(q, src + i * tiles, nullptr, x, y + n * i);
            else up<T, false>(q, nullptr, ref + i * elements, x, y + n * i);
        }
    };
    std::vector<float> a(n * matrices), b(a.size());
    auto read = [&](int mode, auto& host) {
        q.memset(y, 255, host.size() * sizeof(float));
        sweep(mode);
        q.memcpy(host.data(), y, host.size() * sizeof(float));
        q.wait_and_throw();
    };
    read(0, a);
    for (int mode = 1; mode < 4; ++mode) {
        read(mode, b);
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
                std::cerr << "TG mismatch " << T << ' ' << mode << ' ' << i << ' '
                          << a[i] << ' ' << b[i] << std::endl;
                throw std::runtime_error("up mismatch");
            }
        }
        std::cout << "equal " << T << ' ' << mode << ' ' << a.size() << std::endl;
    }
    for (char mode : std::string("0132230132101023")) {
        using Clock = std::chrono::steady_clock;
        auto cpu = std::clock();
        auto begin = Clock::now();
        for (int r = 0; r < 32; ++r) sweep(mode - '0');
        q.wait_and_throw();
        auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        std::cout << "batch " << T << ' ' << mode << ' ' << elapsed << ' '
                  << (std::clock() - cpu) * 1000. / CLOCKS_PER_SEC << std::endl;
        if (elapsed < 10) throw std::runtime_error("short timing batch");
    }
}

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    std::ifstream trunk(argv[1], std::ios::binary), dense(argv[2], std::ios::binary);
    trunk.exceptions(std::ios::failbit | std::ios::badbit);
    dense.exceptions(std::ios::failbit | std::ios::badbit);
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (auto& e : errors) std::rethrow_exception(e);
    }, sycl::property::queue::in_order{});
    auto name = q.get_device().get_info<sycl::info::device::name>();
    std::cout << name << std::endl;
    if (name.find("B570") == std::string::npos || q.get_backend() != sycl::backend::ext_oneapi_level_zero)
        return 3;
    auto* bank = sycl::aligned_alloc_device<Tile>(64, matrices * tiles, q);
    auto* base = sycl::aligned_alloc_device<std::uint16_t>(64, matrices * elements, q);
    auto* x = sycl::malloc_device<float>(4 * 8192, q);
    auto* y = sycl::malloc_device<float>(4 * 64 * 256 * matrices, q);
    if (!bank || !base || !x || !y) throw std::bad_alloc();
    std::vector<Tile> soa(4 * tiles);
    std::vector<char> raw(tiles * sizeof(Tile));
    std::vector<std::uint16_t> ref(4 * elements), out(ref.size());
    auto* src = sycl::malloc_device<Tile>(soa.size(), q);
    auto* dst = sycl::malloc_device<std::uint16_t>(out.size(), q);
    if (!src || !dst) throw std::bad_alloc();
    for (int l = 0; l < 40; ++l) {
        Layer layer{};
        for (int m = 0; m < 4; ++m) {
            std::uint64_t a, b;
            if (!(std::cin >> a >> b)) return 4;
            trunk.seekg(a).read(raw.data(), raw.size());
            dense.seekg(b).read(reinterpret_cast<char*>(ref.data() + m * elements), elements * 2);
            const int stride = (m & 1) ? 8 : 256;
            for (int i = 0; i < elements / 32; ++i) {
                const auto* p = raw.data() + 34 * i;
                const int r = i / stride;
                auto& t = soa[m * tiles + (r / 16) * stride + i % stride];
                std::uint16_t d;
                std::memcpy(&d, p, 2);
                if ((d & 0x7c00) == 0x7c00) return 5;
                std::memcpy(&t.scale[r % 16], p, 2);
                for (int j = 0; j < 8; ++j)
                    std::memcpy(t.values[j][r % 16], p + 2 + 4 * j, 4);
            }
            layer.matrix[m] = src + m * tiles;
        }
        for (int m : {1, 3}) {
            int i = l * 2 + m / 2;
            q.memcpy(bank + i * tiles, soa.data() + m * tiles, tiles * sizeof(Tile));
            q.memcpy(base + i * elements, ref.data() + m * elements, elements * 2);
        }
        q.memcpy(src, soa.data(), soa.size() * sizeof(Tile));
        q.memset(dst, 0xff, out.size() * 2);
        expand(q, layer, dst);
        q.memcpy(out.data(), dst, out.size() * 2);
        q.wait_and_throw();
        for (size_t i = 0; i < out.size(); ++i) {
            if (ref[i] != out[i]) {
                std::cerr << "layer " << l << " index " << i << " expected " << ref[i]
                          << " actual " << out[i] << std::endl;
                return 6;
            }
        }
    }
    sycl::free(src, q);
    sycl::free(dst, q);
    std::cout << "exact " << 40 * out.size() << std::endl;
    std::vector<float> host(4 * 8192);
    for (int i = 0; i < int(host.size()); ++i)
        host[i] = (int((unsigned(i) * 2654435761u) >> 12) - 524288) / 262144.f;
    q.memcpy(x, host.data(), host.size() * sizeof(float)).wait_and_throw();
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < 1000; ++i) (void)Clock::now();
    if (Clock::now() - start > std::chrono::milliseconds(1)) return 7;
    compare<2>(q, bank, base, x, y);
    compare<4>(q, bank, base, x, y);
    sycl::free(bank, q);
    sycl::free(base, q);
    sycl::free(x, q);
    sycl::free(y, q);
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
