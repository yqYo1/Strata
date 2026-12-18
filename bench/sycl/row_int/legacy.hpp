#pragma once
#include <cstdint>

// Interleave the three original GGUF tensor slices exactly as the
// native cache does. The three source regions are separate projection planes.
struct LegacyLayer {
    const uint8_t* records;
    int gate,down,stride;
    float* repeat;
    static constexpr int plane_bytes(int type) {
        return type==8 ? 32768*34 : type==12 ? 4096*144 : type==14 ? 4096*210 : 0;
    }
};
