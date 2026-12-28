
// One stream converts a contiguous physical pool. Tags, indices, offsets
// and all persistent data stay in their original units.
struct Wide {
    sycl::queue &q;
    Buffer<int8_t> data;
    const int8_t *packed;
    const size_t bytes;
    Wide(sycl::queue &q, const Buffer<int8_t> &src, size_t size)
        : q(q), data(q, std::vector<int8_t>(2 * size + guard, 77)), packed(src.ptr), bytes(size) {}

    const int8_t *use(bool change) const {
        if (!change)
            return packed;
        auto *output = data.ptr;
        auto *input = packed;
        q.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> it) {
            size_t i = it[0];
            uint8_t code = uint8_t(input[i]);
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                int m = (code >> (4 * part)) & 7;
                // E2M1 magnitudes on the doubled grid. Half a unit is one.
                int mag = m <= 4 ? m : m == 7 ? 12 : 2 * m - 4;
                output[2 * i + part] = int8_t((code & (8 << (4 * part))) ? -mag : mag);
            }
        });
        return output;
    }

    void proof(const std::vector<int8_t> &src) const {
        need(bytes == src.size(), "stage bytes");
        std::vector<int8_t> out(2 * bytes + guard);
        q.memcpy(out.data(), data.ptr, out.size()).wait_and_throw();
        size_t hist[256] = {};
        constexpr int ref[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        for (size_t i = 0; i < bytes; ++i) {
            const uint8_t code = uint8_t(src[i]);
            ++hist[code];
            need(out[2 * i] == ref[code & 15] && out[2 * i + 1] == ref[code >> 4], "expanded byte");
        }
        for (size_t j = 2 * bytes; j < out.size(); ++j)
            need(out[j] == 77, "wide guard");
        if (bytes >= 1u << 22)
            for (auto n : hist)
                need(n > 0, "E2M1 coverage");
    }
};
