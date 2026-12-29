// Real row projections. The generator prepends the exact signed DPAS
// templates from head_width.cpp. Keep comparisons out of performance data.
static float expand(uint16_t h) { return float(std::bit_cast<sycl::half>(h)); }

template <class T> static void read_exact(const char *name, std::vector<T> &data) {
    FILE *file = std::fopen(name, "rb");
    require(file != nullptr, "file open");
    const bool valid = std::fread(data.data(), sizeof(T), data.size(), file) == data.size() &&
                       std::fgetc(file) == EOF && !std::ferror(file);
    require(std::fclose(file) == 0 && valid, "wrong input size");
}

static float cell(const U32 *weights, int bits, const U32 *acts, U32 n, int m) {
#pragma clang fp contract(off)
    float sum[8]{};
    for (int b = 0; b < blocks; b++) {
        const U32 *tile = weights + ((n / 16) * blocks + b) * words(bits);
        const U32 *a = acts + (m * blocks + b) * 9;
        const auto unit = expand(uint16_t(tile[n % 16 / 2] >> (16 * (n & 1))));
        int dot = 0;
        int base = bits == 8 ? 8 : 4;
        for (int j = 0; j < 32; j++) {
            U32 code = (tile[8 + 16 * (j * base / 32) + n % 16] >> ((j * base) % 32)) & ((1u << base) - 1);
            if (bits == 6)
                code |= ((tile[72 + 16 * (j / 16) + n % 16] >> (2 * (j % 16))) & 3u) << 4;
            const int value = int(code) - (code >> (bits - 1) ? 1 << bits : 0);
            const int input = std::bit_cast<int8_t>(uint8_t(a[1 + j / 4] >> (8 * (j % 4))));
            dot += value * input;
        }
        const float factor = unit * expand(uint16_t(a[0]));
        sum[b % 8] += float(dot) * factor;
    }
    for (int stride = 4; stride; stride /= 2)
        for (int j = 0; j < stride; j++)
            sum[j] += sum[j + stride];
    return sum[0];
}

static int run(const char *name, int count) {
    require(count == 8 || count == 2664 || count == 5328, "wrong number of rows");
    sycl::queue q(
        sycl::gpu_selector_v,
        [](sycl::exception_list errors) {
            for (auto &e : errors)
                std::rethrow_exception(e);
        },
        sycl::property::queue::in_order{});
    require(q.is_in_order() && q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos,
            "wrong device");
    using namespace strata::kernels;
    require(native_q8_1_bytes(K, 8) == 8 * blocks * 36, "Q8_1 stride");
    std::vector<float> x(size_t(count) * K);
    read_exact(name, x);
    require(std::all_of(x.begin(), x.end(), [](float x) { return std::isfinite(x); }),
            "invalid activation");
    std::array<std::vector<U32>, 3> host;
    std::array<std::unique_ptr<Array<U32>>, 3> device;
    for (int r = 0; r < 3; r++) {
        int bits = (r == 0 ? 8 : 6);
        host[r].resize(tiles * words(bits));
        read_exact(r==2 ? "cov6" : std::to_string(bits).c_str(), host[r]);
        device[r] = std::make_unique<Array<U32>>(q, host[r].size());
        device[r]->upload(host[r]);
    }
    Array<float> input(q, 8 * K);
    Array<U32> block(q, 8 * blocks * 9);
    std::vector<U32> qa(block.size);
    constexpr size_t cells = 8 * N;
    Array<float> output(q, 4 * cells + 2 * guard);
    std::vector<float> actual(output.size);
    std::unique_ptr<FILE, decltype(&std::fclose)> out(std::fopen("out", "wbx"), std::fclose);
    require(out != nullptr, "exclusive output");
    unsigned long checks = 0;
    for (int row = 0; row < count; row += 8) {
        q.memcpy(input.data, x.data() + size_t(row) * K, 8 * K * sizeof(float));
        q.memset(block.data, 0xff, block.size * sizeof(U32));
        q.memset(output.data, 0xff, output.size * sizeof(float));
        native_quantize_q8_1(input.data, block.data, K, 8, &q);
        float *p = output.data + guard;
        b60_mtp_q8_multi_soa_probe(device[0]->data, block.data, p, K, N, 8, &q);
        project<8, 8>(q, device[0]->data, block.data, p + cells, N);
        project<6, 8>(q, device[1]->data, block.data, p + 2 * cells, N);
        project<6, 8>(q, device[2]->data, block.data, p + 3 * cells, N);
        q.memcpy(qa.data(), block.data, block.size * sizeof(U32));
        q.memcpy(actual.data(), output.data, output.size * sizeof(float));
        q.wait_and_throw();
        const float *ref = actual.data() + guard;
        for (int j = 0; j < guard; j++)
            require(std::bit_cast<U32>(actual[j]) == 0xffffffffu &&
                        std::bit_cast<U32>(ref[4 * cells + j]) == 0xffffffffu,
                    "output guard");
        require(std::memcmp(ref, ref + cells, cells * sizeof(float)) == 0, "G25 Q8 head");
        require(std::all_of(ref, ref + 4 * cells, [](float x) { return std::isfinite(x); }),
                "invalid logit");
        for (int m = 0; m < 8; m++) {
            for (int b = 0; b < blocks; b++) {
                const U32 *a = qa.data() + 9 * (m * blocks + b);
                float unit = expand(uint16_t(a[0]));
                require(unit >= 0 && std::isfinite(unit), "activation scale");
                for (int j = 0; j < 32; j++) {
                    const float xi = x[size_t(row + m) * K + 32 * b + j];
                    const int v = std::bit_cast<int8_t>(uint8_t(a[1 + j / 4] >> (8 * (j % 4))));
                    require(v >= -127 && std::abs(float(v) * unit - xi) <= 0.57f * unit + 0.000004f,
                            "activation code");
                }
            }
            for (int r = 0; r < 3; r++) {
                for (U32 n : {0u, 15u, 16u, U32(N - 1), noise(row + m) % N}) {
                    float expected = cell(host[r].data(), (r == 0 ? 8 : 6), qa.data(), n, m);
                    float got = ref[(1 + r) * cells + m * N + n];
                    if (std::bit_cast<U32>(expected) != std::bit_cast<U32>(got)) {
                        std::fprintf(stderr, "different cell %s row %d col %u bits %d want %a got %a\n",
                                     name, row + m, n, (r == 0 ? 8 : 6), expected, got);
                        throw std::runtime_error("signed projection");
                    }
                    ++checks;
                }
            }
        }
        require(std::fwrite(ref + cells, sizeof(float), 3 * cells, out.get()) == 3 * cells, "output write");
    }
    require(std::fclose(out.release()) == 0, "output close");
    std::printf("projected %s %d q8 %lu reference %lu guards %lu\n", name, count, (unsigned long)count * N,
                checks, (unsigned long)(count / 8) * 2 * guard);
    return 0;
}
} // namespace row_tg::head

int main(int argc, char **argv) {
    try {
        if (argc != 3)
            return 2;
        return row_tg::head::run(argv[1], std::stoi(argv[2]));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "real head failure: %s\n", e.what());
        return 1;
    }
}
