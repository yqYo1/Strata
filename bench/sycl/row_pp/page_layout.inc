// One input byte per work item. Each head of a four-cell page
// holds 512 packed bytes or 1024 signed, doubled codes.
template<unsigned Layout>
inline void emit_lane(int8_t *dst, size_t input, unsigned half, int8_t x) {
    static_assert(Layout <= 2);
    size_t pos = input * 2 + half;
    if constexpr (Layout == 1) {
        // K request order for DPAS A. [step][row][lane]
        pos = (pos & ~size_t(1023)) | ((pos & 224) << 2) | ((pos & 768) >> 3) | (pos & 31);
    } else if constexpr (Layout == 2) {
        // V request order for DPAS B. [lane][row]
        pos = (pos & ~size_t(1023)) | ((pos & 255) << 2) | ((pos & 768) >> 8);
    }
    dst[pos] = x;
}
