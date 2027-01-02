// Cold-stream decode projections, exact input and output parity first.
// No forward-pass throughput or bus-bandwidth estimate from these clocks.
#include "three_rows.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

using namespace strata::sycl_backend::qwen4_row;
void decode_single_reference(int, const uint8_t *, const float *, const float *, float *);

namespace {
constexpr int plans = 64, words = 2048, capacity = 64, stride = capacity + 2;
void require(bool v, const char *msg) {
    if (!v)
        throw std::runtime_error(msg);
}

double cpu() {
    timespec t;
    require(!clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t), "process clock");
    return 1e6 * t.tv_sec + t.tv_nsec * 1e-3;
}

struct Jobs {
    unsigned long long ptr[capacity];
    int first[capacity + 1];
    int count;
    int tok[capacity], dst[capacity];
};

struct Device {
    sycl::queue q{sycl::gpu_selector_v,
                  [](sycl::exception_list es) {
                      for (auto &e : es)
                          std::rethrow_exception(e);
                  },
                  sycl::property::queue::in_order{}};
    std::vector<void *> buffers;
    template <typename T> T *take(size_t n) {
        auto p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p)
            throw std::bad_alloc();
        buffers.push_back(p);
        return p;
    }
    Jobs *jobs;
    uint8_t *records;
    float *sign, *x, *y;
    unsigned *status;
    decode::Scratch mem;
    Device() {
        require(q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                    q.get_device().get_info<sycl::info::device::name>().find("B570") != std::string::npos,
                "device");
        jobs = take<Jobs>(plans);
        records = take<uint8_t>(256 * Layout::stride(5));
        x = take<float>(plans * 8 * words);
        y = take<float>(plans * stride * words);
        sign = take<float>(Layout::sign_count);
        status = take<unsigned>(42);
        mem.x = take<decode::Packed<2048>>(plans * 8);
        mem.hit = take<decode::Hidden>(plans * capacity);
    }
    ~Device() {
        q.wait();
        for (auto p : buffers)
            sycl::free(p, q);
    }
    decode::Plan plan(int i) const {
        auto *r = jobs + i;
        return {r->ptr, r->first, &r->count, r->dst, r->tok};
    }
    decode::Scratch scratch(int i) const { return {mem.x + 8 * i, mem.hit + capacity * i}; }
    void poison() {
        q.memset(mem.x, 255, sizeof(*mem.x) * 8 * plans);
        q.memset(mem.hit, 255, sizeof(*mem.hit) * capacity * plans);
        q.memset(status, 0, 42 * sizeof(unsigned));
        q.memset(y, 255, plans * stride * words * sizeof(float));
    }
    template <bool down, bool six> void issue(int i, int t, int arm) {
        auto p = plan(i);
        auto s = scratch(i);
        auto output = y + (i * stride + 1) * words;
        switch (arm) {
        case 0:
            decode::project_device<down, six, true, false>(q, t, p, s, output);
            break;
        case 1:
            require(t <= 3, "short width");
            decode::project_device<down, six, true, true>(q, t, p, s, output);
            break;
        case 2:
            decode::decode_three<down, six, false>(q, t, p, s, output);
            break;
        case 3:
            decode::decode_three<down, six, true>(q, t, p, s, output);
            break;
        default:
            throw std::runtime_error("arm");
        }
    }
    void dispatch(int i, int t, int layer, bool down, int arm) {
        if (!down)
            issue<false, false>(i, t, arm);
        else if (layer < 5)
            issue<true, false>(i, t, arm);
        else
            issue<true, true>(i, t, arm);
    }
};

constexpr std::array<int, 4> arms = {0, 1, 2, 3};
bool eligible(int arm, int t) {
    if (arm == 0)
        return true;
    if (arm == 1)
        return t == 2 || t == 3;
    if (arm == 2)
        return t >= 3;
    return t == 3;
}

struct Fixture {
    int layer;
    std::vector<uint8_t> storage;
    std::span<uint8_t> source;
    std::array<Jobs, plans> host{};
    std::vector<float> input = std::vector<float>(plans * 8 * words);
    std::vector<float> signs = std::vector<float>(Layout::sign_count);
    std::vector<float> reference = std::vector<float>(plans * stride * words);
    std::vector<float> result = std::vector<float>(plans * stride * words);
    std::vector<decode::Hidden> projected = std::vector<decode::Hidden>(plans * capacity);
    Device &d;
    size_t record_size;
    Fixture(const std::filesystem::path &path, int l, Device &d)
        : layer(l), d(d), record_size(Layout::stride(l)) {
        // AVX2 and the shared layout contract require a cache-line
        // aligned record even if this allocator only provides max_align_t.
        storage.resize(256 * record_size + 63);
        size_t pad = (64 - reinterpret_cast<uintptr_t>(storage.data()) % 64) % 64;
        source = {storage.data() + pad, 256 * record_size};
        require(record_size % 64 == 0 && reinterpret_cast<uintptr_t>(source.data()) % 64 == 0,
                "row record alignment");
        auto load = [&](auto &vec, const char *name, size_t offset) {
            std::ifstream f(path / name, std::ios::binary);
            auto bytes = std::streamsize(vec.size() * sizeof(vec[0]));
            f.seekg(offset);
            f.read(reinterpret_cast<char *>(vec.data()), bytes);
            require(f.gcount() == bytes, "short asset");
        };
        load(source, "experts.bin", Layout::offset(l));
        load(signs, "row-signs.bin", 0);
        std::ifstream h(path / "native_experts.txt");
        Layout::validate(h, std::filesystem::file_size(path / "experts.bin"), signs);
        uint32_t s = 127;
        for (auto &v : input) {
            s = s * 1664525u + 1013904223u;
            v = (int(s >> 16) - 32768) * 0x1p-15f;
        }
        d.q.memcpy(d.records, source.data(), source.size());
        d.q.memcpy(d.x, input.data(), input.size() * sizeof(float));
        d.q.memcpy(d.sign, signs.data(), signs.size() * sizeof(float));
        d.q.wait_and_throw();
    }
    void load_jobs(int t, int shape) {
        bool stress = shape == 1;
        int cursor = 1, total_hits = 0;
        std::array<int, 9> observed{};
        host.fill(Jobs{});
        for (int i = 0; i < plans; ++i) {
            auto &a = host[i];
            int jobs;
            if (stress)
                jobs = i == 0 ? 0 : i == 1 ? 8 * t : std::min(8, 8 * t / (1 + (i % t)));
            else
                require(std::scanf("%d", &jobs) == 1, "plan input");
            require(0 <= jobs && jobs <= 8 * t, "count");
            a.count = jobs;
            // Nonzero starts model entries staged after resident groups.
            // The stress multiplicity is fixed across a nonempty plan.
            if (stress && i > 1 && jobs * (1 + i % t) < 8 * t)
                a.first[0] = 1;
            for (int j = 0; j < jobs; ++j) {
                int m;
                if (stress)
                    m = i == 1 ? 1 : 1 + (i % t);
                else
                    require(std::scanf("%d", &m) == 1, "row count");
                require(0 < m && m <= t && a.first[j] + m <= 8 * t, "invalid multiplicity");
                ++observed[m];
                a.first[j + 1] = a.first[j] + m;
                // Negative control for locality: keep the job sizes but
                // use the same experts in consecutive calls.
                int e = ((shape == 2 ? j : cursor++) * 173 + 17) & 255;
                a.ptr[j] = reinterpret_cast<unsigned long long>(d.records + e * record_size);
                for (int r = a.first[j]; r < a.first[j + 1]; ++r) {
                    a.tok[r] = (i + t - 1 - r % t) % t;
                    a.dst[r] = 8 * t - 1 - r;
                }
            }
            total_hits += a.first[jobs] - a.first[0];
        }
        require(total_hits > 0, "missing jobs");
        if (stress)
            for (int n = 1; n <= t; n++)
                require(observed[n] > 0, "missed shape");
        std::printf("shape %d %d %d %d", layer, t, shape, total_hits);
        for (int i = 1; i <= t; ++i)
            std::printf(" %d", observed[i]);
        std::puts("");
        d.q.memcpy(d.jobs, host.data(), sizeof(host)).wait_and_throw();
    }

    void parity(int t, int arm) {
        auto &q = d.q;
        d.poison();
        auto sign = d.sign + layer * (2048 + 512);
        for (int i = 0; i < plans; ++i) {
            auto mem = d.scratch(i);
            auto plan = d.plan(i);
            decode::prepare<false, false>(q, t, d.x + i * 8 * words, sign, mem, plan);
            d.dispatch(i, t, layer, false, arm);
            decode::prepare<true, true, true>(q, t, d.x + i * 8 * words, sign + 2048, mem, plan, d.status,
                                              layer);
            d.dispatch(i, t, layer, true, arm);
        }
        std::array<unsigned, 42> count;
        q.memcpy(count.data(), d.status, sizeof(count));
        q.memcpy(result.data(), d.y, result.size() * sizeof(float));
        q.wait_and_throw();
        require(!count[0] &&
                    count[1] ==
                        std::count_if(host.begin(), host.end(), [](auto &a) { return a.count > 0; }) &&
                    count[2 + layer] == plans,
                "nonfinite or skipped submit");
        if (!arm) {
            q.memcpy(projected.data(), d.mem.hit, sizeof(decode::Hidden) * projected.size())
                .wait_and_throw();
            std::memset(reference.data(), 255, reference.size() * sizeof(float));
            for (int i = 0; i < plans; i++) {
                auto &a = host[i];
                for (int j = 0; j < a.count; j++) {
                    size_t offset = a.ptr[j] - reinterpret_cast<unsigned long long>(d.records);
                    require(offset % record_size == 0 && offset + record_size <= source.size(),
                            "expert bounds");
                    for (int r = a.first[j]; r < a.first[j + 1]; ++r) {
                        auto out = reference.data() + (i * stride + 1 + a.dst[r]) * words;
                        decode_single_reference(layer, source.data() + offset, signs.data(),
                                                input.data() + (8 * i + a.tok[r]) * words, out);
                    }
                }
            }
        }
        require(!std::memcmp(reference.data(), result.data(), result.size() * sizeof(float)),
                "AVX2 output or border");
        check_hidden();
    }

    void check_hidden() {
        std::vector<decode::Hidden> seen(projected.size());
        auto bytes = seen.size() * sizeof(decode::Hidden);
        d.q.memcpy(seen.data(), d.mem.hit, bytes).wait_and_throw();
        require(std::memcmp(seen.data(), projected.data(), bytes) == 0,
                "Gate/Up, packed intermediate or unused hit");
    }

    void time(int t, bool down, int arm, int order) {
        auto &q = d.q;
        constexpr int cycles = 8;
        auto batch = [&] {
            for (int i = 0; i < plans; ++i)
                d.dispatch(i, t, layer, down, arm);
        };
        batch();
        // Poison the output after warm-up, keeping the quantized inputs
        // for both projections live. Recheck both red zones and holes.
        if (down) {
            q.memset(d.y, 255, plans * stride * words * sizeof(float));
        } else {
            auto hit = d.mem.hit;
            q.parallel_for(sycl::range<1>(plans * capacity * 1024), [=](sycl::id<1> idx) {
                int j = idx[0] / 1024, k = idx[0] % 1024;
                float v = sycl::bit_cast<float>(0xffffffffu);
                (k < 512 ? hit[j].gate : hit[j].up)[k % 512] = v;
            });
        }
        q.wait_and_throw();
        double u = cpu();
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < cycles; ++j)
            batch();
        q.wait_and_throw();
        auto end = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(end - start).count();
        u = cpu() - u;
        if (down) {
            q.memcpy(result.data(), d.y, result.size() * sizeof(float)).wait_and_throw();
            require(!std::memcmp(result.data(), reference.data(), result.size() * sizeof(float)),
                    "timed Down");
        } else
            check_hidden();
        std::printf("time %d %d %d %d %d %d %.3f %.3f\n", layer, t, int(down), order, arm, cycles * plans,
                    us, u);
    }

    void trial(int t, int shape) {
        load_jobs(t, shape);
        for (auto a : arms)
            if (eligible(a, t))
                parity(t, a);
        std::printf("exact %d %d %d\n", layer, t, shape);
        if (t == 1 || shape == 1)
            return;
        int n = t == 3 ? 4 : 2;
        for (int round = 0; round < 2 * n; ++round) {
            int row = round < n ? round : 2 * n - 1 - round;
            for (int part = 0; part < 2; part++) {
                bool down = (part ^ (round & 1)) != 0;
                for (int col = 0; col < n; ++col) {
                    int k = (row + (round < n ? col : n - 1 - col)) % n;
                    time(t, down, t > 3 ? k * 2 : k, round * n + col);
                }
            }
        }
        std::fflush(stdout);
    }
};

} // namespace

int main(int argc, char **argv) try {
    require(argc == 2, "model root");
    Device d;
    for (int layer : {0, 5}) {
        Fixture f(argv[1], layer, d);
        for (int t = 1; t <= 8; ++t) {
            f.trial(t, 1);
            f.trial(t, 0);
            if (t > 1)
                f.trial(t, 2);
        }
    }
    int extra;
    require(std::scanf("%d", &extra) == EOF && std::feof(stdin), "trailing rows");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "projection test failed: %s\n", e.what());
    return 1;
}
