#include "prefill.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace row_hc::prefill;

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
    constexpr int tiles = elements / 512;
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
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
