#pragma once
#include <cstdint>

// Interleave the three original GGUF tensor slices exactly as the
// native cache does. The three source regions are separate projection planes.
struct LegacyLayer {
    const uint8_t* records;
    int gate,down,stride;
    float* repeat;
};
