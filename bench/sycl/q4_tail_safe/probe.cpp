#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <vector>

using namespace sycl::ext::intel::esimd;
#include "rows.inc"

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero ||
        q.get_device().get_info<sycl::info::device::name>().find("B570") == std::string::npos) return 2;
    constexpr int cap = 2051, pages = 513, stride = 2176;
    std::vector<int> ids(cap), table(pages), got(cap * 2 * stride, -1);
    for (int i = 0; i < cap; ++i) ids[i] = (i * 53 + 17) % cap;
    for (int i = 0; i < pages; ++i) table[i] = pages - 1 - i;
    auto idx = sycl::malloc_device<int>(cap, q);
    auto pt = sycl::malloc_device<int>(pages, q);
    auto out = sycl::malloc_device<int>(got.size(), q);
    if (!idx || !pt || !out) return 3;
    q.memcpy(idx, ids.data(), cap * sizeof(int));
    q.memcpy(pt, table.data(), pages * sizeof(int));
    q.memcpy(out, got.data(), got.size() * sizeof(int));
    std::fprintf(stderr, "launch tail scan\n");
    q.parallel_for(sycl::range<1>(cap * 2 * stride / 32), [=](sycl::id<1> item) SYCL_ESIMD_KERNEL {
        const int offset = int(item[0]) * 32;
        const int row = offset / stride, n = 1 + row / 2, head = row % 2;
        const int fallback = ((pt[idx[0] >> 2] * 2 + head) << 2) + (idx[0] & 3);
        const auto mapped = cell_rows(idx, pt, offset % stride, n, head, 2, 2, 3, fallback);
        block_store<int, 32>(out + offset, mapped);
    }).wait_and_throw();
    q.memcpy(got.data(), out, got.size() * sizeof(int)).wait_and_throw();
    sycl::free(out, q);
    sycl::free(pt, q);
    sycl::free(idx, q);
    for (int i = 0; i < int(got.size()); ++i) {
        const int n = i / (2 * stride) + 1, head = i / stride % 2, col = i % stride;
        const int cell = ids[col < n ? col : 0];
        const int expected = table[cell / 4] * 8 + head * 4 + cell % 4;
        if (got[i] != expected) {
            std::fprintf(stderr, "width=%d head=%d col=%d got=%d expected=%d\n", n, head, col, got[i], expected);
            return 1;
        }
    }
    std::printf("tail PASS %zu\n", got.size());
}
