// SPDX-License-Identifier: MIT
// Qwen4 SYCL checks for the decode drafter and its prefill handoff.
// The reference here is independent of the device's tiling and partial reductions.
#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include <dpct/dpct.hpp>
#include "strata/core/dflash2.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/qwen4_mtp_prefill_upload.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/qwen4_decode_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dflash2_prefill.hpp"
#include "b60_mtp_q8_cache.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/qwen4_prefill_gdn.hpp"
#include "strata/prefill/qwen4_prefill_projection.hpp"
#include "strata/kernels/qwen4_prefill_dispatch.hpp"
#include "strata/kernels/iq_dequant_expert.hpp"
#include <fstream>
#include "strata/prefill/qwen4_window.hpp"
#include "strata/prefill/qwen4_prefill_transfer.hpp"
#include "../q4_prefill_admission.hpp"
#include <atomic>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::kernels {
// Existing production prefill interface, defined in qsa_select.dp.cpp.
void qsa_block_scores_reduce(const float*, int64_t, int64_t, int64_t, const float*, const float*,
                             const int32_t*, int64_t, int64_t, float*, void*);
}

namespace {
using namespace strata;
constexpr int H = 2048, G = 8, D = 128, KV = 2, Q = G * KV;
constexpr int B = 8, R = 2064, W = 2048, T = 5 * H, V = 248320;
static_assert(D * Q == H && core::kCompiledGeometry.n_embd == H);
static_assert(core::dflash2_causal_attention("", core::kGeometryName));
static_assert(!core::dflash2_causal_attention("", "flash_next"));

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

template<class E> std::vector<E> readback(sycl::queue& q, const E* p, size_t n) {
    std::vector<E> result(n);
    q.memcpy(result.data(), p, n * sizeof(E)).wait_and_throw();
    return result;
}

template<class E> class Buffer {
    sycl::queue& q;
    size_t size;
    E* base;
    static constexpr int border = 128;
public:
    Buffer(sycl::queue& queue, size_t n) : q(queue), size(n), base(sycl::malloc_device<E>(n + 2 * border, q)) {
        if (!base) throw std::bad_alloc();
        q.memset(base, 0xa5, (size + border * 2) * sizeof(E)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(base, q); }
    E* get() { return base + border; }
    void set(const std::vector<E>& x) {
        check(x.size() == size, "host fixture size");
        q.memcpy(get(), x.data(), size * sizeof(E)).wait_and_throw();
    }
    std::vector<E> read() {
        auto all = readback(q, base, size + 2 * border);
        auto intact = [](const E* start) {
            auto p = reinterpret_cast<const unsigned char*>(start);
            return std::all_of(p, p + border * sizeof(E), [](unsigned char c) { return c == 0xa5; });
        };
        check(intact(all.data()) && intact(all.data() + border + size), "USM guard");
        return {all.begin() + border, all.end() - border};
    }
};

struct ComponentTestQueue {
    std::shared_ptr<std::atomic<bool>> failed = std::make_shared<std::atomic<bool>>(false);
    sycl::queue* q = dpct::get_current_device().create_in_order_queue_with_handler(
        [flag = failed](sycl::exception_list list) noexcept { if (list.size()) flag->store(true); });

    ComponentTestQueue() = default;
    ComponentTestQueue(const ComponentTestQueue&) = delete;
    ~ComponentTestQueue() {
        if (q) dpct::get_current_device().destroy_queue(q);
    }
    void drain() const {
        q->wait_and_throw();
        check(!failed->load(), "asynchronous component probe failure");
    }
};

void test_balanced_prefill_window() {
    using strata::prefill::qwen4::balanced_prefill_window;
    for (const int64_t chunk : {256, 320, 384, 512, 768, 1024, 2048, 4096, 8192}) {
        for (int64_t upper = 2 * chunk; upper <= 65536; upper += chunk) {
            for (int64_t mark = upper; mark <= (1 << 20); mark += upper) {
                for (const int64_t n : {mark - 1, mark, mark + 1, mark + chunk}) {
                    const int64_t cap = std::min(n, upper);
                    const int64_t w = balanced_prefill_window(n, cap, chunk);
                    check(w > chunk && w <= cap, "invalid prefill loan");
                    if (n == cap) {
                        check(w == n, "split a one-pass request");
                        continue;
                    }
                    const int64_t count = (n + cap - 1) / cap;
                    check(w % chunk == 0 && count * w >= n && (count - 1) * w < n,
                          "sweep count changed");
                    check(w == 2 * chunk || (w - chunk) * count < n, "oversized prefill loan");
                }
            }
        }
    }
    std::puts("balanced prefill PASS 9 chunks");
}

void check_component_test_environment(bool trace) {
    auto setting = [](const char* name, const char* value) {
        const char* p = std::getenv(name);
        check(p && !std::strcmp(p, value), name);
    };
    setting("UR_ENABLE_LAYERS", trace ?
            "UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION" : "UR_LAYER_PARAMETER_VALIDATION");
    setting("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu");
    setting("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "1");
    setting("NEOReadDebugKeys", "1");
    setting("EnableDirectSubmission", "0");
    setting("STRATA_SYCL_PREFILL_SAME_QUEUE", "1");
    setting("STRATA_SYCL_VERIFY_NATIVE_CAPTURE", "0");
    setting("STRATA_COPY_ENGINE", "0");
    setting("STRATA_ESIMD_LV", "2");
    setting("SYCL_CACHE_PERSISTENT", "0");
    setting("ZES_ENABLE_SYSMAN", "0");
}

#include "score.inc"

std::vector<float> values(size_t n, uint32_t seed) {
    std::vector<float> x(n);
    for (float& v : x) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        v = (static_cast<int>(seed & 1023) - 512) / 512.f;
    }
    return x;
}

#include "head.inc"
#include "expert.inc"
#include "gdn.inc"

// Exercise the real block packer, but compute the reference directly
// from GGML rows. Integer units of 1/16 make all orders of the FP32
// reduction exact, including the two halves of a packed Q4_0 block.
void prefill_projection(sycl::queue& q, bool fc) {
    constexpr int cols = 128;
    const int k = fc ? T : H, rows = fc ? H : 256, matrices = fc ? 1 : 2;
    const int blocks = k / 32, per_matrix = rows * blocks;
    constexpr uint16_t bits[] = {0, 0x3400, 0xb400, 0x3800, 0xb800, 0x3c00, 0xbc00, 0x3400};
    constexpr int factors[] = {0, 1, -1, 2, -2, 4, -4, 1};
    static_assert(T * 11 * 8 * 4 * 4 < (1 << 24));
    uint32_t state = fc ? 251u : 1234567u;
    auto next = [&] {
        state ^= state << 13;
        state ^= state >> 17;
        return state ^= state << 5;
    };
    std::vector<uint8_t> ggml(size_t(matrices) * per_matrix * 18);
    std::vector<int> scale(matrices * per_matrix);
    for (int b = 0; b < matrices * per_matrix; ++b) {
        const unsigned s = next() & 7;
        auto* p = &ggml[size_t(b) * 18];
        p[0] = uint8_t(bits[s]);
        p[1] = uint8_t(bits[s] >> 8);
        scale[b] = factors[s];
        for (int i = 0; i < 16; ++i) p[2 + i] = uint8_t(next());
    }
    std::vector<int8_t> codes(cols * k);
    std::vector<float> d(cols * blocks);
    for (auto& v : codes) v = int8_t(int(next() % 23) - 11);
    for (auto& v : d) v = float(1 << (next() % 3)) * 0.25f;
    Buffer<uint8_t> raw(q, ggml.size()), tiled(q, ggml.size());
    Buffer<int8_t> x(q, codes.size());
    Buffer<float> xd(q, d.size());
    Buffer<float> y(q, size_t(matrices) * cols * rows);
    raw.set(ggml);
    x.set(codes);
    xd.set(d);
    kernels::Df2Mat args[2]{};
    for (int i = 0; i < matrices; ++i) {
        const size_t off = size_t(i) * per_matrix * 18;
        auto* pack = tiled.get() + off;
        kernels::df2_q4_tile(raw.get() + off, pack, pack + per_matrix * 16, k, per_matrix, &q);
        args[i] = {pack, y.get() + size_t(i) * rows * cols, rows, true};
    }
    q.wait_and_throw();
    auto reference = [&](int row, int c) {
        int sum = 0;
        for (int b = 0; b < blocks; ++b) {
            const auto* nibble = &ggml[size_t(row * blocks + b) * 18 + 2];
            const auto* a = &codes[c * k + b * 32];
            int dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += (int(nibble[j] & 15) - 8) * a[j];
                dot += (int(nibble[j] >> 4) - 8) * a[j + 16];
            }
            sum += dot * scale[row * blocks + b] * int(4 * d[c * blocks + b]);
        }
        return float(sum) * 0.0625f;
    };
    const std::vector<float> sentinel(size_t(matrices) * rows * cols, 0x1p24f);
    int checked = 0;
    for (int n : {9, 127, 128}) {
        y.set(sentinel);
        kernels::df2_gemm(args, matrices, x.get(), xd.get(), k, n, &q);
        q.wait_and_throw();
        auto legacy = y.read();
        y.set(sentinel);
        kernels::df2_prefill_gemm(args, matrices, x.get(), xd.get(), k, n, &q);
        q.wait_and_throw();
        auto result = y.read();
        check(result == legacy, "panel raw projection differs");
        for (int i = 0; i < matrices; ++i)
            for (int c = 0; c < cols; ++c)
                for (int r = 0; r < rows; ++r) {
                    const size_t at = (size_t(i) * cols + c) * rows + r;
                    if (c >= n) {
                        if (result[at] != sentinel[at]) throw std::runtime_error("panel column overwrite");
                        continue;
                    }
                    if (result[at] == sentinel[at]) throw std::runtime_error("missing projection output");
                    if (n != 9 && r >= 8 && r < rows - 8 && (r % 127) != c % 127) continue;
                    if (result[at] != reference(i * rows + r, c))
                        throw std::runtime_error("raw Q4_0 mismatch " + std::to_string(i) + "/" +
                                                 std::to_string(c) + "/" + std::to_string(r));
                    ++checked;
                }
    }
    check(raw.read() == ggml && x.read() == codes && xd.read() == d, "input mutation");
    tiled.read();
    std::printf("prefill projection PASS K=%d scalar=%d\n", k, checked);
}

// Use exact powers of two as the quantization step. Each lane takes
// a turn owning the block maximum. Include both sides of even ties.
void prefill_quant_boundaries(sycl::queue& q) {
    constexpr int n = 128;
    const float units[] = {0, -0.f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, -3.5f, 3.5f,
                           -126.5f, 126.5f, 0.499f, 0.501f, -0.499f, -0.501f};
    const int expected[] = {0, 0, 0, 0, 2, -2, 2, -2, -4, 4, -126, 126, 0, 1, 0, -1};
    std::vector<float> data(n * T), scales(n * T / 32);
    std::vector<int8_t> codes(n * T);
    for (int b = 0; b < n * T / 32; ++b) {
        if (b % 37 == 0) continue;
        const int sign = (b / 32) % 2 ? 1 : -1;
        scales[b] = float(1 << (b % 7)) / 8;
        for (int j = 0; j < 32; ++j) {
            const int u = (b / 32 + j) % 16;
            bool peak = j == (b % 32);
            data[32 * b + j] = scales[b] * (peak ? 127 * sign : units[u]);
            codes[32 * b + j] = int8_t(peak ? 127 * sign : expected[u]);
        }
    }
    Buffer<float> x(q, data.size()), xd(q, scales.size());
    Buffer<int8_t> xq(q, codes.size());
    x.set(data);
    kernels::df2_quant_rows(x.get(), T, n, xq.get(), xd.get(), &q);
    q.wait_and_throw();
    check(xd.read() == scales && xq.read() == codes && x.read() == data, "quantization boundaries");
    std::puts("prefill quantization PASS ties and maxima");
}

// Keep a nonzero RMS with a known result and use a different signed
// activation on each row. Quantize the independently specified output.
void prefill_rms_boundaries(sycl::queue& q) {
    constexpr int n = 127;
    std::vector<float> h(n * H), gamma(H);
    std::vector<int8_t> expected(n * H);
    for (int i = 0; i < H; ++i) {
        int block = i / 32;
        int unit = i % 32 == block % 32 ? 127 : (i * 17 + 3) % 251 - 125;
        gamma[i] = block % 19 ? float(unit) : 0.f;
        for (int r = 0; r < n; ++r) {
            const int at = r * H + i;
            h[at] = (i * (1 + r) + r) % 7 < 3 ? 1.f : -1.f;
            expected[at] = int8_t(h[at] * gamma[i]);
        }
    }
    Buffer<float> x(q, h.size()), g(q, H), norm(q, h.size()), xd(q, h.size() / 32);
    Buffer<int8_t> xq(q, h.size());
    x.set(h);
    g.set(gamma);
    kernels::df2_rms_quant(x.get(), g.get(), norm.get(), n, H, 0.f, xq.get(), xd.get(), &q);
    q.wait_and_throw();
    auto y = norm.read(), scales = xd.read();
    check(xq.read() == expected && x.read() == h && g.read() == gamma, "RMS codes");
    for (size_t i = 0; i < y.size(); ++i) {
        const float value = float(expected[i]);
        const float step = (i % H) / 32 % 19 ? 1.f : 0.f;
        if (!(std::abs(y[i] - value) <= std::abs(value) * 0x1p-20f &&
              std::abs(scales[i / 32] - step) <= step * 0x1p-20f))
            throw std::runtime_error("RMS normalized value or scale");
    }
    std::puts("prefill RMS PASS signed rows and zero blocks");
}

// Exercise the actual host-USM lifetime guard on an in-order queue.
// A local status slot simulates a consumed error, without faulting the device.
void prefill_transfer(sycl::queue& q) {
    using Host = sycl::usm_allocator<uint32_t, sycl::usm::alloc::host>;
    using Transfer = strata::prefill::qwen4::PromptTransfer;
    constexpr size_t n = 2048;
    constexpr size_t bytes = n * sizeof(uint32_t);
    Buffer<uint32_t> dev(q, n);
    std::vector<uint32_t, Host> src(n, 0u, Host(q)), dst(n, 0u, Host(q));
    for (int mode = 0; mode < 6; ++mode) {
        std::atomic<bool> failed{false};
        for (size_t i = 0; i < n; ++i) src[i] = uint32_t(i + 13 + mode);
        std::fill(dst.begin(), dst.end(), 0u);
        sycl::event download;
        bool caught = false;
        try {
            Transfer transfer(q, failed);
            transfer.copy(dev.get(), src.data(), bytes, mode != 0);
            check(transfer.pending() == (mode != 0), "prefill upload lifetime");
            if (mode <= 1) {
                transfer.copy(dst.data(), dev.get(), bytes);
                check(!transfer.pending(), "dependent download did not complete");
            } else {
                download = q.memcpy(dst.data(), dev.get(), bytes);
                if (mode == 2) transfer.finish();
                // 3 cancels without an explicit finish, 4 unwinds, 5 rejects.
                if (mode == 4) throw std::logic_error("simulated prefill cancellation");
                if (mode == 5) {
                    failed.store(true);
                    transfer.finish();
                }
            }
        } catch (const std::exception& e) {
            caught = (mode == 4 && std::string(e.what()) == "simulated prefill cancellation") ||
                     (mode == 5 && std::string(e.what()) == "Qwen4 prefill queue failed");
            if (!caught) throw;
        }
        if (mode > 1)
            check(download.get_info<sycl::info::event::command_execution_status>() ==
                  sycl::info::event_command_status::complete, "prefill download incomplete");
        check(caught == (mode >= 4) && failed.load() == (mode == 5) && src == dst, "prefill transfer");
        if (failed.load()) {
            bool rejected = false;
            try { Transfer again(q, failed); }
            catch (const std::runtime_error& e) {
                rejected = std::string(e.what()) == "Qwen4 prefill queue failed";
            }
            check(rejected, "reused failed prefill queue");
        }
        check(dev.read() == std::vector<uint32_t>(src.begin(), src.end()), "prefill upload");
    }
    std::puts("short prefill transfer PASS sync, dependent, explicit, cancel, unwind, sticky");
}

void prefill_taps(sycl::queue& q) {
    for (int n : {1, 7, 8, 2047, 2048}) {
        Buffer<float> input(q, n * H), output(q, n * T);
        auto x = values(n * H, n + 3);
        for (int slot = 0; slot < 5; ++slot) {
            for (auto& v : x) v += 1.0f;
            input.set(x);
            kernels::df2_tap_rows(input.get(), output.get() + H * slot, T, H, 1, n, &q);
        }
        auto y = output.read();
        for (int r = 0; r < n; ++r)
            for (int s = 0; s < 5; ++s)
                for (int d = 0; d < H; ++d)
                    check(y[r * T + s * H + d] == x[r * H + d] - (4 - s), "prefill tap stride");
    }
    std::puts("prefill taps PASS rows=1,7,8,2047,2048 hc=1 slots=5");
}

// Evaluate one dense masked attention in double. Epoch misses are dropped before
// the softmax. Every query uses its own strict sliding-window lower bound.
std::vector<double> reference(int pos, int epoch, const std::vector<float>& query,
                              const std::vector<float>& kr, const std::vector<float>& vr,
                              const std::vector<float>& kb, const std::vector<float>& vb,
                              const std::vector<int64_t>& tags) {
    std::vector<double> ref(B * H);
    for (int r = 0; r < B; ++r) for (int h = 0; h < Q; ++h) {
        int kv = h / G, offset = r * H + h * D;
        double sum = 0;
        for (int j = std::max(0, pos + r - W + 1); j <= pos + r; ++j) {
            if (j < pos && tags[j % R] != (int64_t(epoch) << 32 | j)) continue;
            const int index = D * (j < pos ? kv * R + j % R : (j - pos) * KV + kv);
            const float* key = (j < pos ? kr : kb).data() + index;
            const float* value = (j < pos ? vr : vb).data() + index;
            double score = 0;
            for (int d = 0; d < D; ++d) score += double(query[offset + d]) * key[d];
            double w = std::exp(score / std::sqrt(double(D)));
            sum += w;
            for (int d = 0; d < D; ++d) ref[offset + d] += w * value[d];
        }
        check(sum > 0 && std::isfinite(sum), "reference softmax");
        for (int d = 0; d < D; ++d) ref[offset + d] /= sum;
    }
    return ref;
}

void decode_attention(sycl::queue& q) {
    const auto query = values(B * H, 5), kr = values(KV * R * D, 17), kb = values(B * KV * D, 29);
    Buffer<float> queries(q, query.size()), keys(q, kr.size()), vals(q, kr.size());
    Buffer<float> block_keys(q, kb.size()), block_vals(q, kb.size());
    Buffer<int32_t> meta(q, 2);
    Buffer<int64_t> stamp(q, R);
    Buffer<int8_t> codes(q, B * H);
    Buffer<float> scales(q, B * H / 32), part(q, kernels::kDf2PartChunks * (Q / 4) * 32 * 130);
    queries.set(query);
    keys.set(kr);
    block_keys.set(kb);
    auto launch = [&](bool causal) {
        kernels::df2_attention(queries.get(), keys.get(), vals.get(), block_keys.get(), block_vals.get(),
                               meta.get(), R, W, Q, KV, part.get(), codes.get(), scales.get(), &q,
                               stamp.get(), meta.get() + 1, causal);
        q.wait_and_throw();
    };
    int runs = 0;
    double worst_scale = 0, worst_l2 = 0, worst_code = 0;
    for (int pos : {0, 61, 2047, 2048, 2064, 4325, 1048568}) {
        constexpr int epoch = 11;
        std::vector<int64_t> tags(R, -1);
        auto vr = values(kr.size(), 32 + pos), vb = values(kb.size(), 77);
        for (int j = std::max(pos - R, 0); j < pos; ++j) {
            bool stale = (pos - j) % 23 == 0;
            tags[j % R] = (int64_t(epoch - stale) << 32) | j;
            if (stale || pos - j >= W - B) {
                // Make one leaked epoch or window boundary measurable.
                for (int h = 0; h < KV; ++h) {
                    auto it = vr.begin() + D * (h * R + j % R);
                    std::fill_n(it, D, stale ? -1024.f : 12.f);
                }
            }
        }
        meta.set({pos, epoch});
        stamp.set(tags);
        vals.set(vr);
        auto ref = reference(pos, epoch, query, kr, vr, kb, vb, tags);
        for (int variant : {2, 1}) for (int chunk : {64, 128}) {
            kernels::df2_attention_variant(variant);
            kernels::df2_attention_chunk(chunk);
            block_vals.set(vb);
            launch(true);
            auto x = codes.read();
            auto s = scales.read();
            double error = 0, norm = 0;
            for (int b = 0; b < B * H / 32; ++b) {
                double amax = 0;
                for (int i = b * 32; i < (b + 1) * 32; ++i) amax = std::max(amax, std::abs(ref[i]));
                check(amax > 0 && s[b] > 0 && std::isfinite(s[b]), "scale");
                worst_scale = std::max(worst_scale, std::abs(s[b] * 127.0 / amax - 1));
                for (int i = b * 32; i < (b + 1) * 32; ++i) {
                    double e = x[i] * double(s[b]) - ref[i];
                    worst_code = std::max(worst_code, std::abs(e) / s[b]);
                    error += e * e;
                    norm += ref[i] * ref[i];
                }
            }
            worst_l2 = std::max(worst_l2, std::sqrt(error / norm));
            std::printf("mask pos=%d variant=%d chunk=%d rel_l2=%.8g max_scale=%.8g max_lsb=%.8g\n",
                        pos, variant, chunk, std::sqrt(error / norm), worst_scale, worst_code);
            check(worst_scale <= 0.00025 && worst_code <= 0.55 && worst_l2 <= 0.008, "causal oracle");
            auto poisoned = vb;
            std::fill(poisoned.end() - KV * D, poisoned.end(), 512.f);
            block_vals.set(poisoned);
            launch(true);
            auto p = codes.read();
            auto t = scales.read();
            check(std::equal(x.begin(), x.begin() + 7 * H, p.begin()) &&
                  std::equal(s.begin(), s.begin() + 7 * H / 32, t.begin()) && s.back() != t.back(),
                  "future value mask");
            if (!pos) {
                launch(false);
                check(scales.read().front() != s.front(), "noncausal control");
            }
            ++runs;
        }
    }
    part.read();
    kernels::df2_attention_variant(0);
    kernels::df2_attention_chunk(0);
    std::printf("decode attention PASS masks=%d\n", runs);
}
}  // namespace

namespace strata::core {
struct Dflash2DecodeParity {
    struct Output {
        std::vector<float> hidden, logits;
        std::array<int32_t, 7> tokens{};
        std::array<float, 7> probs{};
    };

    static Output block(Dflash2Drafter& d, const float* taps, int n, int pos, bool graph) {
        const int anchor = 731 + 3 * n;
        auto& q = *d.cs_;
        Output out;
        std::string err;
        q.memset(d.logits_, 0xff, d.ndraft_ * V * sizeof(float));
        q.memset(d.fn_, 0xff, B * H * sizeof(float));
        q.memset(d.d_out_, 0xff, 64 * sizeof(int32_t));
        if (graph) {
            check(d.draft(taps, n, pos, anchor, out.tokens.data(), out.probs.data(), err), err);
        } else {
            d.stage(n, pos, B, pos + n, anchor);
            check(d.record_context(taps, n, err), err);
            check(d.record_block(err), err);
            q.memcpy(out.tokens.data(), d.d_out_, d.ndraft_ * sizeof(int32_t));
            q.memcpy(out.probs.data(), d.d_out_ + 16, d.ndraft_ * sizeof(float));
        }
        q.wait_and_throw();
        out.hidden = readback(q, d.fn_, B * H);
        out.logits = readback(q, d.logits_, d.ndraft_ * V);
        for (const auto& v : {&out.hidden, &out.logits})
            check(std::all_of(v->begin(), v->end(), [](float x){ return std::isfinite(x); }), "nonfinite block");
        for (int i = 0; i < 7; ++i) {
            if (i < d.ndraft_)
                check(out.tokens[i] >= 0 && out.tokens[i] < V && out.probs[i] > 0 && out.probs[i] <= 1,
                      "invalid draft");
            else check(!out.tokens[i] && !out.probs[i], "inactive draft");
        }
        return out;
    }

    static void compare_decode_head(Dflash2Drafter& d, const Output& graph, int n) {
        namespace dh = kernels::qwen4_decode_head;
        const auto route = dh::select(d.decode_head_mode_, d.head_type_, d.head_w_,
                                      H, V, d.ndraft_, d.xq_, d.device_, d.cs_);
        const int mode = d.ndraft_ == dh::rows ? d.decode_head_mode_ : 0;
        check(static_cast<int>(route) == mode && d.exec_[n] && d.captured_decode_head_[n] == 1 + mode,
              "decode projection dispatch");
        auto& q = *d.cs_;
        const size_t count = size_t(d.ndraft_) * V;
        // All graph outputs have been copied and the queue is drained.
        // The reference consumes exactly the hidden rows just produced.
        q.memset(d.logits_, 0xff, count * sizeof(float));
        kernels::native_quantize_q8_1(d.fn_ + H, d.xq_, H, d.ndraft_, &q);
        kernels::native_mmvq(d.head_type_, d.head_w_, d.xq_, d.logits_, H, V, d.ndraft_, &q);
        const auto ref = readback(q, d.logits_, count);
        check(!dpct::strata_common_async_failed.load() && ref.size() == graph.logits.size() &&
              std::memcmp(ref.data(), graph.logits.data(), count * sizeof(float)) == 0, "head replay logits");
        std::printf("head replay payload=%d width=%d route=%d values=%zu\n", n, d.ndraft_, mode, count);
    }

    static void compare(const Output& eager, const Output& graph) {
        check(eager.hidden == graph.hidden, "graph hidden");
        check(eager.logits == graph.logits, "graph logits");
        check(eager.tokens == graph.tokens && eager.probs == graph.probs, "graph selection");
        // Compare selector inputs across separate BF16 and Q4 processes.
        uint64_t digest = 14695981039346656037ull;
        for (const auto* buffer : {&graph.hidden, &graph.logits}) {
            auto data = reinterpret_cast<const uint8_t*>(buffer->data());
            for (size_t i = 0; i < buffer->size() * sizeof(float); ++i)
                digest = (digest ^ data[i]) * 1099511628211ull;
        }
        std::printf("selector input=%016llx", static_cast<unsigned long long>(digest));
        for (int i = 0; i < 7; ++i) std::printf(" %d/%.9g", graph.tokens[i], graph.probs[i]);
        std::puts("");
    }

    using Drafter = Dflash2Drafter;
    using Clock = std::chrono::steady_clock;

    // Capture only after the eager block completes. No new waits between kernels.
    struct Witness {
        std::vector<int32_t> meta;
        std::vector<int64_t> tags;
        std::vector<uint8_t> codes;
        std::vector<std::vector<float>> stages;
        std::vector<std::string> names;
    };

    static Witness witness(Drafter& d, const float* taps) {
        check(d.N_ == H && d.HD_ == D && d.NKV_ == KV && d.NH_ == Q, "witness geometry");
        auto& q = *d.cs_;
        Witness w;
        w.meta = readback(q, d.d_meta_, 32 + 16 * D);
        w.tags = readback(q, d.tag_, B);
        w.codes = readback(q, d.xqc_, B * H);
        auto save = [&](std::string name, const float* p, size_t n) {
            w.names.push_back(name);
            w.stages.push_back(readback(q, p, n));
        };
        save("taps", taps, B * T);
        save("fc", d.fcy_, B * H);
        save("context-scale", d.xdc_, B * H / 32);
        for (int l = 0; l < d.L_; ++l) {
            save("ring-key-" + std::to_string(l), d.kring_[l], B * KV * D);
            save("ring-value-" + std::to_string(l), d.vring_[l], B * KV * D);
        }
        save("last-query", d.q_, B * H);
        save("last-query-normalized", d.qn_, B * H);
        save("last-key", d.kblk_, B * KV * D);
        save("last-value", d.v_, B * KV * D);
        save("last-projection", d.o_, B * H);
        save("last-normalized", d.xn_, B * H);
        save("last-kernel", d.dyn_, B * d.conv_stride());
        save("last-mlp", d.mlp_, B * H);
        save("residual", d.h_, B * H);
        return w;
    }

    static void compare_eager(const Output& ref, const Output& now, const Witness& a,
                              const Witness& b, const char* phase, int iteration, bool same_layout) {
        check(a.names == b.names, "witness stages");
        bool good = true;
        auto compare = [&](const char* key, const auto& x, const auto& y) {
            check(x.size() == y.size(), "witness size");
            size_t first = x.size(), count = 0;
            double peak = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                if (x[i] == y[i] && std::isfinite(double(x[i]))) continue;
                if (!count++) first = i;
                peak = std::max(peak, std::abs(double(x[i]) - double(y[i])));
            }
            if (count) {
                good = false;
                std::fprintf(stderr, "drift %s %d %s first=%zu count=%zu ref=%.17g trial=%.17g peak=%.17g\n",
                             phase, iteration, key, first, count, double(x[first]), double(y[first]), peak);
            }
        };
        compare("metadata", a.meta, b.meta);
        compare("tags", a.tags, b.tags);
        compare("context-codes", a.codes, b.codes);
        for (size_t i = 0; i < a.names.size(); ++i)
            compare(a.names[i].c_str(), a.stages[i], b.stages[i]);
        compare("final-normalized", ref.hidden, now.hidden);
        if (same_layout) {
            compare("logits", ref.logits, now.logits);
            compare("tokens", ref.tokens, now.tokens);
            compare("probabilities", ref.probs, now.probs);
        }
        check(good, "eager witness drift");
    }

    static constexpr std::array<unsigned, 16> modes = {
        0, 1, 3, 5, 7, 9, 17, 25, 33, 41, 49, 57, 59, 61, 63, 127
    };

    static void clear_prompt(Drafter& d) {
        d.reset();
        for (int l = 0; l < d.L_; ++l) {
            d.cs_->memset(d.kring_[l], 0xa5, size_t(R) * KV * D * sizeof(float));
            d.cs_->memset(d.vring_[l], 0x5a, size_t(R) * KV * D * sizeof(float));
        }
        d.cs_->memset(d.tag_, 0xff, R * sizeof(int64_t)).wait_and_throw();
    }

    struct Snapshot {
        std::vector<float> kv;
        std::vector<int64_t> tags;
        std::vector<std::shared_ptr<Drafter::LogChunk>> chunks;
        Output next;
    };

    static Snapshot run_prompt(Drafter& d, const float* input, const float* graph, int rows,
                               int start, unsigned mode) {
        clear_prompt(d);
        std::string err;
        std::fprintf(stderr, "checked context begin %u rows %d\n", mode, rows);
        check(d.prefill_context(input, rows, start, mode, err), err);
        std::fprintf(stderr, "checked context end %u rows %d\n", mode, rows);
        const int end = start + rows;
        check(d.have_ctx_ == end && d.ring_hi_ == end && d.pend_pos0_ == -1 &&
              d.graph_taps_ == graph, "published range or graph");
        Snapshot s;
        check(d.debug_ring(s.kv, s.tags, err), err);
        check(s.tags.size() == R && s.kv.size() == 10 * R * KV * D, "prompt ring extent");
        for (int j = 0; j < R; ++j) {
            const int p = start + (j + R - start % R) % R;
            const int64_t stamp = p < end ? (int64_t(d.epoch_) << 32) | p : -1;
            check(s.tags[j] == stamp && d.slot_pos_[j] == (d.log_on_ ? stamp : -1), "prompt tag");
            s.tags[j] = p < end ? p : -1;
        }
        check(d.log_on_ || d.cur_.chunks.empty(), "unexpected prompt log");
        s.chunks = d.cur_.chunks;
        if (d.log_on_) {
            for (int i = start; i < end; ++i) check(d.cur_.logged(i), "missing prompt activation");
        }
        s.next = block(d, graph, 1, end, true);
        check(d.graph_taps_ == graph && d.ring_hi_ == end + 1, "graph after prompt");
        return s;
    }

    static void same_prompt(const Snapshot& ref, const Snapshot& candidate) {
        check(ref.tags == candidate.tags && ref.kv.size() == candidate.kv.size() &&
              !std::memcmp(ref.kv.data(), candidate.kv.data(), ref.kv.size() * sizeof(float)), "prompt K/V");
        check(ref.chunks.size() == candidate.chunks.size(), "prompt log shape");
        for (size_t j = 0; j < ref.chunks.size(); ++j) {
            auto& a = ref.chunks[j];
            auto& b = candidate.chunks[j];
            check(bool(a) == bool(b), "prompt sparse log");
            if (!a) continue;
            check(a->q == b->q && a->ok == b->ok && a->d.size() == b->d.size() &&
                  !std::memcmp(a->d.data(), b->d.data(), a->d.size() * sizeof(float)), "prompt log content");
        }
        check(ref.next.hidden == candidate.next.hidden && ref.next.logits == candidate.next.logits &&
              ref.next.tokens == candidate.next.tokens && ref.next.probs == candidate.next.probs,
              "prompt changed next captured draft");
    }

    static void prompt_edges(Drafter& d, const float* input) {
        clear_prompt(d);
        std::string err;
        for (unsigned m : {2u, 8u, 128u, 255u})
            check(!d.prefill_context(input, 1, 0, m, err), "invalid panel policy");
        check(!d.prefill_context(nullptr, 1, 0, 1, err) &&
              !d.prefill_context(input, 0, 0, 1, err) &&
              !d.prefill_context(input, W + 1, 0, 1, err) &&
              !d.prefill_context(input, 1, -1, 1, err) &&
              !d.prefill_context(input, 2, 1048575, 1, err) && d.have_ctx_ == 0 &&
              d.cur_.chunks.empty(), "invalid panel range");
        check(d.prefill_context(input, 257, 249, 127, err), err);
        auto parked = d.cur_.chunks;
        auto original = *parked[1];
        check(d.prefill_context(input + 4 * T, 138, 257, 127, err), err);
        check(parked[0] == d.cur_.chunks[0] && parked[1] != d.cur_.chunks[1] &&
              parked[1]->q == original.q && parked[1]->d == original.d && parked[1]->ok == original.ok &&
              d.cur_.chunks[1]->q != original.q && d.have_ctx_ == 506, "shared chunk mutation");
        const auto current = d.cur_.chunks;
        const int old_epoch = d.epoch_;
        // Throw after a real asynchronous staging submission. The same
        // scope guard as prefill_context must drain before storage dies.
        std::vector<int32_t> source(129, 1234567), result(129, -1);
        struct Rejected {};
        try {
            Drafter::PrefillDrain guard{d};
            d.cs_->memcpy(d.rb_pos_, source.data(), source.size() * sizeof(int32_t));
            d.cs_->memcpy(result.data(), d.rb_pos_, result.size() * sizeof(int32_t));
            throw Rejected{};
        } catch (const Rejected&) {}
        check(result == source && d.epoch_ == old_epoch + 1 && d.ring_hi_ == 0 &&
              current == d.cur_.chunks && std::all_of(std::begin(d.slot_pos_), std::end(d.slot_pos_),
              [](int64_t x) { return x == -1; }), "unsafe error exit");
        check(d.common_queue_.ready(), "cleanly drained host cancellation rejected");
        int64_t rebuilt = 0, missing = 0;
        check(d.rebuild(249, 506, &rebuilt, &missing, err) && rebuilt == 257 && !missing, "log recovery");
        check(d.prefill_context(input, 1, 1048575, 127, err), err);
        check(d.have_ctx_ == 1048576 && d.cur_.logged(1048575), "last physical activation");
    }

    static void prompt_checks(Drafter& d, const float* input, const float* graph) {
        prompt_edges(d, input);
        int checked = 0;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 127, 128, 129, 255, 256, 257, 792, 1254, 2046, 2047, 2048}) {
            const int start = n == 2046 ? 1048576 - n - 9 : R - 125;
            auto ref = run_prompt(d, input, graph, n, start, 0);
            for (unsigned mode : modes) {
                if (!mode) continue;
                same_prompt(ref, run_prompt(d, input, graph, n, start, mode));
                ++checked;
            }
        }
        d.log_on_ = false;
        auto ref = run_prompt(d, input, graph, 257, 239, 0);
        for (unsigned mode : modes)
            if (mode) same_prompt(ref, run_prompt(d, input, graph, 257, 239, mode));
        d.log_on_ = true;
        check(checked == 300, "comparison count");
        std::printf("prefill panel PASS comparisons=%d no-log=15 recovery=257\n", checked);
    }

    static void prompt_benchmark(Drafter& d, const float* input, bool reverse) {
        std::string err;
        double worst = 0;
        for (int i = 0; i < 256; ++i) {
            auto t = Clock::now();
            worst = std::max(worst, std::chrono::duration<double, std::micro>(Clock::now() - t).count());
        }
        std::printf("clock_us=%.6f reverse=%d\n", worst, int(reverse));
        for (int n : {2046, 1254, 792}) {
            for (int round = -1; round < int(modes.size()); ++round) {
                for (size_t j = 0; j < modes.size(); ++j) {
                    // Each arm follows every other arm once within a circuit
                    // of the timed rounds, at each ordinal exactly once.
                    const size_t k = reverse ? modes.size() - j - 1 : j;
                    const size_t offset = k % 2 ? (k + 1) / 2 : modes.size() - k / 2;
                    const unsigned mode = modes[(offset + std::max(0, round)) % modes.size()];
                    clear_prompt(d);
                    const auto begin = Clock::now();
                    const bool ok = d.prefill_context(input, n, 33184 - 2047, mode, err);
                    const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
                    check(ok, err);
                    check(d.pend_pos0_ == -1 && d.ring_hi_ == 33184 - 2047 + n &&
                          d.cur_.logged(d.ring_hi_ - 1), "timed dispatch");
                    check(us >= 2000 && us >= worst * 1000, "ineligible clock or short batch");
                    std::printf("panel n=%d round=%d mode=%u us=%.3f\n", n, round, mode, us);
                }
            }
        }
    }

    static void ring(Dflash2Drafter& d, unsigned mode = 0) {
        // Use real draft weights, deterministic taps, and distinct logical histories.
        constexpr int resume = 2048, end = 2136, next = 2060, lo = next - (W - 1);
        Buffer<float> context(*d.cs_, end * T);
        context.set(values(end * T, 8));
        std::vector<int32_t> big(end), other(160, 11);
        for (int i = 0; i < end; ++i) big[i] = i + 127;
        std::string err;
        bool cold = false;
        d.reset();
        check(d.begin_request(big.data(), end, 0, &cold) && !cold, "fresh lineage");
        check(d.prefill_context(context.get(), resume, 0, mode, err), err);
        d.note_rows(big.data(), resume, 0);
        std::vector<float> before;
        std::vector<int64_t> tags;
        check(d.debug_ring(before, tags, err), err);
        check(before.size() == 10 * R * KV * D && tags.size() == R, "ring size");
        for (int p = lo; p < resume; ++p)
            check(tags[p] == (int64_t(d.epoch()) << 32 | p), "first fill");
        auto verify_ring = [&] {
            std::vector<float> after;
            check(d.debug_ring(after, tags, err), err);
            check(before.size() == after.size(), "ring changed shape");
            for (int p = lo; p < resume; ++p) {
                check(tags[p] == (int64_t(d.epoch()) << 32 | p), "rebuild stamp");
                for (int plane = 0; plane < 10 * KV; ++plane) {
                    const size_t at = (plane * R + p) * D;
                    check(!std::memcmp(before.data() + at, after.data() + at, D * sizeof(float)),
                          "rebuild K/V mismatch");
                }
            }
        };
        check(d.prefill_context(context.get() + resume * T, end - resume, resume, mode, err), err);
        d.note_rows(big.data() + resume, end - resume, resume);
        check(d.begin_request(big.data(), next, resume, &cold) && !cold && !d.last_missing &&
              d.last_rebuilt == end - R - lo, "rewind");
        verify_ring();
        check(d.begin_request(other.data(), other.size(), 0, &cold), "new lineage");
        check(d.prefill_context(context.get() + 3 * T, other.size(), 0, mode, err), err);
        d.note_rows(other.data(), other.size(), 0);
        check(d.begin_request(big.data(), next, resume, &cold) && !cold && d.last_swapped &&
              d.last_rebuilt == resume - lo && !d.last_missing, "parked lineage");
        verify_ring();
        d.reset();
        check(d.begin_request(big.data(), next, resume, &cold) && cold &&
              d.last_missing == resume - lo && !d.last_rebuilt, "cold restore");
        std::printf("ring PASS rewind=%d swapped=%d cold=%d\n", end - R - lo, resume - lo, resume - lo);
    }

    static void run(const char* pack, const char* trunk, bool q4) {
        NativeHead head;
        std::string err;
        check(head.load({trunk}, H, V, err), err);
        Buffer<float> taps(dpct::get_in_order_queue(), B * T);
        taps.set(values(B * T, 245));
        Dflash2Drafter d;
        const bool panel = std::getenv("STRATA_Q4_PANEL_FIXTURE") != nullptr;
        check(d.load(pack, 0, err, panel), err);
        check(d.common_queue_.ready() == panel, "prefill error channel");
        check(d.cs_->is_in_order() && d.cb_q4_ == q4 && d.ring_log_on(), "drafter configuration");
        auto embed = [](const int32_t* ids, int n, float* out, sycl::queue* queue) {
            queue->parallel_for(sycl::range<1>(n * H), [=](sycl::id<1> i) {
                const unsigned j = i[0];
                out[j] = (int((j * 257 + ids[j / H] * 13) % 4093) - 2046) / 4096.f;
            });
        };
        check(d.bind_raw(embed, head.weights(), head.type(), V, {}, err), err);
        auto raw = block(d, taps.get(), 8, 0, false);
        const bool probe = std::getenv("STRATA_DF2_EAGER_CHECK") != nullptr;
        Witness initial;
        auto repeat = [&](const Output& ref, const Witness& states, const char* phase) {
            for (int i = 1; i <= 64; ++i) {
                auto next = block(d, taps.get(), 8, 0, false);
                compare_eager(ref, next, states, witness(d, taps.get()), phase, i, true);
            }
            std::fprintf(stderr, "eager %s PASS repeats=64\n", phase);
        };
        if (probe) {
            check(!panel && d.ndraft_ == 7, "eager fixture settings");
            initial = witness(d, taps.get());
            repeat(raw, initial, "raw");
        }
        const char* requested = std::getenv("STRATA_QWEN4_DF2_HEAD");
        const char* skip = std::getenv("STRATA_B60_HEAD_Q8_SOA");
        const bool raw_case = skip && std::strcmp(skip, "0") == 0;
        check(!raw_case || requested, "raw head case without route");
        if (raw_case) {
            check(!panel && kernels::b60_mtp_q8_cache_requested() && !kernels::b60_head_q8_soa_requested(),
                  "head skip settings");
            // Exercise removal of a pending candidate without exhausting VRAM.
            kernels::b60_register_dense_q8_candidate(head.weights(), V, H, 0);
        }
        const bool configured = d.prepare_decode_head(head, err);
        if (raw_case) {
            kernels::b60_build_dense_q8_caches();
            check(!kernels::b60_has_mtp_q8_cache(head.weights()), "deferred repack after fallback");
            if (std::strcmp(requested, "0")) {
                check(!configured && err.find("requires registered Q8 weights") != std::string::npos,
                      "unregistered candidate selected");
                for (auto* graph : d.exec_) check(!graph, "graph before head validation");
                std::puts("decode head refusal PASS");
                return;
            }
        }
        check(configured, err);
        check(!requested || (requested[0] == '0' + d.decode_head_mode_ && requested[1] == 0), "head option");
        const bool soa = kernels::b60_has_mtp_q8_cache(head.weights());
        check(head.type() == 8 && soa == !raw_case, "unexpected full Unbound Q8_0 head layout");
        if (soa) for (int n = 1; n <= 7; ++n)
            check(kernels::b60_cached_mtp_q8_weight(head.weights(), V, H, n, 0) == head.weights(),
                  "missing in-place draft head registration");
        auto prepared = block(d, taps.get(), 8, 0, false);
        if (probe) {
            auto after = witness(d, taps.get());
            compare_eager(raw, prepared, initial, after, "transition", 0, false);
            repeat(prepared, after, "prepared");
        } else if (raw.hidden != prepared.hidden) {
            compare_eager(raw, prepared, {}, {}, "transition", 0, false);
        }
        check(raw.hidden == prepared.hidden, "head changed block");
        double err2 = 0, norm = 0, peak = 0;
        for (size_t i = 0; i < raw.logits.size(); ++i) {
            double x = raw.logits[i], e = x - prepared.logits[i];
            err2 += e * e;
            norm += x * x;
            peak = std::max(peak, std::abs(e));
        }
        std::printf("head type=%d soa=%d rows=%d rel_l2=%.9g abs_max=%.9g\n",
                    head.type(), soa, V, std::sqrt(err2 / norm), peak);
        check(norm > 0 && std::sqrt(err2 / norm) <= 0.00001 && peak <= 0.0001 &&
              raw.tokens == prepared.tokens, "head parity");
        d.reset();
        check(d.prepare(taps.get(), err), err);
        if (const char* key = std::getenv("STRATA_Q4_PANEL_FIXTURE")) {
            const std::string action(key);
            Buffer<float> context(*d.cs_, W * T);
            auto baseline = values(W * T, 314);
            context.set(baseline);
            if (action == "check") {
                prefill_quant_boundaries(*d.cs_);
                prefill_rms_boundaries(*d.cs_);
                prefill_projection(*d.cs_, true);
                prefill_projection(*d.cs_, false);
                prompt_checks(d, context.get(), taps.get());
                ring(d, 127);
                // Local input records may disappear as soon as the copy path
                // returns. The failure path must also drain dependent work.
                for (int path = 0; path < 4; ++path) {
                    std::array<int32_t, 21> records;
                    for (int i = 0; i < 21; ++i) records[i] = 113 * path + i;
                    const auto expected = records;
                    std::array<int32_t, 21> result{};
                    sycl::event readback;
                    bool threw = false;
                    try {
                        Qwen4MtpPrefillUpload upload(*d.cs_);
                        upload.submit(d.rb_pos_, records.data(), sizeof(records));
                        if (path == 0) upload.wait_copy();
                        else {
                            readback = d.cs_->memcpy(result.data(), d.rb_pos_, sizeof(result));
                            if (path == 1) upload.wait_all();
                            if (path == 3) throw std::logic_error("simulated staging failure");
                        }
                    } catch (const std::logic_error& e) {
                        check(path == 3 && std::string(e.what()) == "simulated staging failure", e.what());
                        threw = true;
                    }
                    records.fill(-1);
                    if (path == 0) d.cs_->memcpy(result.data(), d.rb_pos_, sizeof(result)).wait_and_throw();
                    else check(readback.get_info<sycl::info::event::command_execution_status>() ==
                               sycl::info::event_command_status::complete, "MTP prefill drain");
                    check(result == expected && threw == (path == 3) && d.common_queue_.ready(),
                          "MTP prefill record lifetime");
                }
                std::puts("MTP prefill upload PASS copy, full, early, exception");
                prefill_transfer(*d.cs_);
                // Exercise the terminal update guard on its own error slot.
                // No new queue or runtime failure. Unsuccessful returns and
                // exceptions both have to wait for an actual outstanding copy.
                for (int reason = 0; reason < 3; ++reason) {
                    Qwen4DraftQueue status;
                    status.failed_ = std::make_shared<std::atomic<bool>>(false);
                    const int32_t ticket = 57 + reason;
                    sycl::event issued;
                    bool returned = false;
                    try {
                        Qwen4DraftQueue::Update update(status, d.cs_);
                        issued = d.cs_->memcpy(d.rb_pos_, &ticket, sizeof(ticket));
                        if (reason == 2) throw std::logic_error("simulated update failure");
                        returned = update.finish(reason == 0);
                    } catch (const std::logic_error& e) {
                        check(reason == 2 && std::string(e.what()) == "simulated update failure", e.what());
                    }
                    check(issued.get_info<sycl::info::event::command_execution_status>() ==
                              sycl::info::event_command_status::complete &&
                          status.ready() == (reason == 0) && returned == status.ready(),
                          "incomplete terminal update");
                    int32_t result = 0;
                    d.cs_->memcpy(&result, d.rb_pos_, sizeof(result)).wait_and_throw();
                    check(result == ticket && d.common_queue_.ready(), "terminal update copy");
                    if (reason) {
                        bool blocked = false;
                        try {
                            Qwen4DraftQueue::Update again(status, d.cs_);
                        } catch (const std::runtime_error& e) {
                            blocked = std::string(e.what()) == "inactive Qwen4 draft queue";
                        }
                        check(blocked, "terminal update accepted on failed queue");
                    }
                }
                std::puts("terminal update PASS success, false, exception");
                // Isolated in-order pair for MTP's optional shared-expert
                // branch. Each queue writes a distinct cell in the scratch.
                {
                    Qwen4DraftQueue status;
                    struct Registered {
                        sycl::queue* q;
                        ~Registered() {
                            Qwen4DraftQueue::drain(q);
                            dpct::get_current_device().destroy_queue(q);
                        }
                    } front{status.create_checked()}, side{status.create_linked()};
                    check(front.q != side.q && front.q->is_in_order() && side.q->is_in_order() &&
                          front.q->get_context() == d.cs_->get_context() &&
                          side.q->get_context() == d.cs_->get_context(), "linked MTP queue");
                    for (int pass = 0; pass < 2; ++pass) {
                        const std::array<int32_t, 2> values{{73 + pass, 55 - pass}};
                        bool rejected = false;
                        try {
                            Qwen4DraftQueue::Update update(status, front.q, side.q);
                            front.q->memcpy(d.rb_pos_, values.data(), sizeof(int32_t));
                            side.q->memcpy(d.rb_pos_ + 1, values.data() + 1, sizeof(int32_t));
                            if (pass) status.failed_->store(true);
                            update.finish(true);
                        } catch (const std::runtime_error& e) {
                            check(pass && std::string(e.what()) == "Qwen4 draft queue failed", e.what());
                            rejected = true;
                        }
                        std::array<int32_t, 2> readback{};
                        d.cs_->memcpy(readback.data(), d.rb_pos_, sizeof(values)).wait_and_throw();
                        check(readback == values && rejected == bool(pass) &&
                              status.ready() == !pass && d.common_queue_.ready(), "MTP queue isolation");
                    }
                }
                std::puts("linked MTP queue PASS completion and rejection");
                // Inject the state set by the async callback after a real
                // submission. No device error or reset is requested.
                const auto saved = d.cur_.chunks;
                const int prior = d.epoch_;
                bool rejected = false;
                try {
                    Drafter::PrefillDrain guard{d};
                    d.cs_->memset(d.rb_pos_, 0, 4);
                    d.common_queue_.failed_->store(true);
                    d.common_queue_.finish(d.cs_);
                    guard.complete = true;
                } catch (const std::runtime_error& e) {
                    rejected = std::string(e.what()) == "Qwen4 draft queue failed";
                }
                check(rejected && saved == d.cur_.chunks && d.epoch_ == prior + 1 &&
                      d.ring_hi_ == 0 && !d.prefill_context(context.get(), 1, 0, 127, err),
                      "prefill error publication");
                const int32_t request = 481;
                std::array<int32_t, 7> proposals;
                proposals.fill(-1);
                bool cold = false;
                check(!d.begin_request(&request, 1, 0, &cold) &&
                      !d.context(context.get(), 1, 0, err) &&
                      !d.draft(taps.get(), 1, 0, request, proposals.data(), nullptr, err) &&
                      err == "inactive Qwen4 draft queue" && saved == d.cur_.chunks &&
                      d.pend_pos0_ == -1 && d.epoch_ == prior + 1 &&
                      std::all_of(proposals.begin(), proposals.end(), [](int id) { return id == -1; }),
                      "draft published after async error");
                std::puts("prefill queue PASS sticky error, context and decode blocked");
            } else if (action == "trace") {
                auto ref = run_prompt(d, context.get(), taps.get(), 129, 251, 0);
                for (unsigned mode : modes)
                    if (mode) same_prompt(ref, run_prompt(d, context.get(), taps.get(), 129, 251, mode));
                std::printf("prefill panel TRACE PASS rows=129\n");
            } else {
                check(action == "first" || action == "second", "panel action");
                prompt_benchmark(d, context.get(), action == "second");
            }
            check(context.read() == baseline, "prompt taps changed");
            check(taps.read() == values(B * T, 245), "decode taps changed");
            std::printf("prefill panel COMPLETE %s\n", key);
            return;
        }
        int pos = 0;
        for (int n = 1; n <= 8; ++n) {
            taps.set(values(B * T, 78 + n));
            auto graph = block(d, taps.get(), n, pos, true);
            if (requested) compare_decode_head(d, graph, n);
            auto direct = block(d, taps.get(), n, pos, false);
            compare(direct, graph);
            pos += n;
        }
        for (int width = 6; width >= 1; --width) {
            d.set_max_drafts(width);
            auto graph = block(d, taps.get(), 1, pos, true);
            if (requested) compare_decode_head(d, graph, 1);
            auto direct = block(d, taps.get(), 1, pos, false);
            compare(direct, graph);
            ++pos;
        }
        std::printf("decode graph PASS selector=%s payloads=8 widths=7 vocab=%d\n", q4 ? "q4" : "bf16", V);
        ring(d);
        if (requested) {
            check(!dpct::strata_common_async_failed.load(), "decode head queue");
            check(!d.prepare_decode_head(head, err) && err.find("after capture") != std::string::npos,
                  "head mutation after capture");
        }
    }
};
}  // namespace strata::core

namespace strata::kernels {
void decode_combine_mixed8(const float*, const float*, const int32_t*, const int32_t*,
                           const float*, const float*, float*, int, void*);
}

static void check_decode_mixed(sycl::queue& q) {
    constexpr int width = 2048;
    auto release = [&](float* p) { q.wait(); sycl::free(p, q); };
    std::unique_ptr<float, decltype(release)> cpu(sycl::malloc_host<float>(64 * width, q), release);
    check(cpu != nullptr, "mapped rows");
    int runs = 0;
    for (int n = 2; n <= 8; ++n) {
        Buffer<float> gpu(q, n * 8 * width), weight(q, n * 8), shared(q, n * width), out(q, n * width);
        Buffer<int32_t> rows(q, n * 8), count(q, 1);
        for (int trial = 0; trial < (n == 8 ? 35 : 3); ++trial) {
            std::vector<float> hit(n * 8 * width), w(n * 8), sh(n * width), ref(n * width);
            std::vector<int32_t> plan(n * 8, -1);
            int used = 0;
            for (int r = n * 8 - 1; r >= 0; --r) {
                const int mask = trial == 0 ? 0 : trial == 1 ? 255 : trial == 2 ?
                    (r / 8 % 2 ? 85 : 170) : (trial - 3) * 8 + r / 8;
                const bool on_gpu = mask & (1 << (r % 8));
                if (on_gpu) plan[used++] = r;
                w[r] = (r % 13 + 1) / 37.0f;
                for (int j = r * width; j < (r + 1) * width; ++j) {
                    const float value = ((j * 67 + trial) % 773 - 386) / 93.0f;
                    hit[j] = on_gpu ? value : NAN;
                    cpu.get()[j] = on_gpu ? NAN : value;
                }
            }
            for (int i = 0; i < n * width; ++i) {
                sh[i] = (i % 29 - 14) / 47.0f;
                float sum = 0;
                for (int k = 0; k < 8; ++k) {
                    const int r = i / width * 8 + k;
                    const int j = r * width + i % width;
                    const float v = ((j * 67 + trial) % 773 - 386) / 93.0f;
                    sum = std::fma(v, w[r], sum);
                }
                ref[i] = sum + sh[i];
            }
            gpu.set(hit);
            rows.set(plan);
            count.set({used});
            weight.set(w);
            shared.set(sh);
            strata::kernels::decode_combine_mixed8(gpu.get(), cpu.get(), rows.get(), count.get(),
                                                   weight.get(), shared.get(), out.get(), n, &q);
            const auto actual = out.read();
            check(std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)) == 0, "mixed decode order");
            ++runs;
        }
    }
    check(!dpct::strata_common_async_failed.load(), "mixed decode async");
    std::printf("decode mixed PASS runs=%d masks=256\n", runs);
}

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    auto& q = dpct::get_in_order_queue();
    const auto device = q.get_device().get_info<sycl::info::device::name>();
    check(device.find("B570") != std::string::npos && q.is_in_order(), "expected in-order B570");
    auto widths = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
    for (size_t w : {16u, 32u})
        check(std::find(widths.begin(), widths.end(), w) != widths.end(), "unsupported subgroup");
    std::printf("device=%s\n", device.c_str());
    if (argc == 2 && std::string(argv[1]).starts_with("gdn-")) {
        prefill_gdn_test::run(argv[1]);
    } else if (argc == 3 && std::string(argv[1]).starts_with("expert-")) {
        prefill_expert_test::run(argv[1], argv[2]);
    } else if (argc == 3 && std::string(argv[1]).starts_with("head-")) {
        decode_head_test::run(argv[1], argv[2]);
    } else if (argc == 2 && std::string(argv[1]).starts_with("score-")) {
        prefill_score_test::run(argv[1]);
    } else if (argc == 2 && std::string(argv[1]) == "mask") {
        test_balanced_prefill_window();
        prefill_taps(q);
        decode_attention(q);
        check_decode_mixed(q);
    } else if (argc == 4 && (std::string(argv[1]) == "q4" || std::string(argv[1]) == "bf16")) {
        strata::core::Dflash2DecodeParity::run(argv[2], argv[3], std::string(argv[1]) == "q4");
    } else {
        throw std::runtime_error("expected mask, {gdn|score}-{trace|check|first|second} or {head|expert}-ACTION TRUNK or {q4|bf16} PACK TRUNK");
    }
    q.wait_and_throw();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "DFlash2 parity failed: %s\n", e.what());
    return 1;
}
