// SPDX-License-Identifier: MIT
// Qwen4 SYCL checks for the decode drafter and its prefill handoff.
// The reference here is independent of the device's tiling and partial reductions.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/dflash2.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/dflash2.hpp"
#include "b60_mtp_q8_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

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

    static void ring(Dflash2Drafter& d) {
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
        check(d.context(context.get(), resume, 0, err), err);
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
        check(d.context(context.get() + resume * T, end - resume, resume, err), err);
        d.note_rows(big.data() + resume, end - resume, resume);
        check(d.begin_request(big.data(), next, resume, &cold) && !cold && !d.last_missing &&
              d.last_rebuilt == end - R - lo, "rewind");
        verify_ring();
        check(d.begin_request(other.data(), other.size(), 0, &cold), "new lineage");
        check(d.context(context.get() + 3 * T, other.size(), 0, err), err);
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
        check(d.load(pack, 0, err), err);
        check(d.cs_->is_in_order() && d.cb_q4_ == q4 && d.ring_log_on(), "drafter configuration");
        auto embed = [](const int32_t* ids, int n, float* out, sycl::queue* queue) {
            queue->parallel_for(sycl::range<1>(n * H), [=](sycl::id<1> i) {
                const unsigned j = i[0];
                out[j] = (int((j * 257 + ids[j / H] * 13) % 4093) - 2046) / 4096.f;
            });
        };
        check(d.bind_raw(embed, head.weights(), head.type(), V, {}, err), err);
        auto raw = block(d, taps.get(), 8, 0, false);
        bool soa = head.build_q8_soa_cache();
        check(head.type() == 8 && soa, "expected full Unbound Q8_0 SoA head");
        if (soa) for (int n = 1; n <= 7; ++n)
            check(kernels::b60_cached_mtp_q8_weight(head.weights(), V, H, n, 0) == head.weights(),
                  "missing in-place draft head registration");
        auto prepared = block(d, taps.get(), 8, 0, false);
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
        int pos = 0;
        for (int n = 1; n <= 8; ++n) {
            taps.set(values(B * T, 78 + n));
            auto graph = block(d, taps.get(), n, pos, true);
            auto direct = block(d, taps.get(), n, pos, false);
            compare(direct, graph);
            pos += n;
        }
        for (int width = 6; width >= 1; --width) {
            d.set_max_drafts(width);
            auto graph = block(d, taps.get(), 1, pos, true);
            auto direct = block(d, taps.get(), 1, pos, false);
            compare(direct, graph);
            ++pos;
        }
        std::printf("decode graph PASS selector=%s payloads=8 widths=7 vocab=%d\n", q4 ? "q4" : "bf16", V);
        ring(d);
    }
};
}  // namespace strata::core

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    auto& q = dpct::get_in_order_queue();
    const auto device = q.get_device().get_info<sycl::info::device::name>();
    check(device.find("B570") != std::string::npos && q.is_in_order(), "expected in-order B570");
    std::printf("device=%s\n", device.c_str());
    if (argc == 2 && std::string(argv[1]) == "mask") {
        prefill_taps(q);
        decode_attention(q);
    } else if (argc == 4 && (std::string(argv[1]) == "q4" || std::string(argv[1]) == "bf16")) {
        strata::core::Dflash2DecodeParity::run(argv[2], argv[3], std::string(argv[1]) == "q4");
    } else {
        throw std::runtime_error("expected mask or {q4|bf16} PACK TRUNK");
    }
    q.wait_and_throw();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "DFlash2 parity failed: %s\n", e.what());
    return 1;
}
