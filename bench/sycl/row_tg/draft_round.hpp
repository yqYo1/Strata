// Host-only TG diagnostics. Keep the kernel and graph identical to the
// speed trial. Check both intermediate data and strict self-reproducibility.
struct Changes {
    long n = 0;
    double max_abs = 0;
    void add(float a, float b) {
        if (!std::memcmp(&a, &b, sizeof(float)))
            return;
        require(std::isfinite(a) && std::isfinite(b), "nonfinite difference");
        ++n;
        max_abs = std::max(max_abs, std::abs(double(a) - b));
    }
};

struct Report {
    Changes m, den, o, codes, scales;
    long nominal = 0, backwards = 0, pairs = 0, aligned = 0, rows = 0;
    double error = 0;

    static float add(float a, float b) {
        volatile float r = a + b;
        return r;
    }
    // Each basis output is one FP32 probability, before normalization.
    // Test subgroup orders independently of within-lane reduction.
    void test(const float *line, int keys) {
        float a[8]{}, b[8]{}, c[8]{}, d[8]{};
        double exact = 0;
        for (int i = 0; i < 8; ++i) {
            const float *w = line + 2 + 4 * i;
            for (int j = 0; j < 4; ++j) {
                require((4 * i + j < keys) ? (w[j] > 0 && w[j] <= 1) : (w[j] == 0),
                        "masked key contribution");
                exact += w[j];
                a[i] = add(a[i], w[j]);
            }
            b[i] = a[i];
            c[i] = d[i] = add(add(w[0], w[1]), add(w[2], w[3]));
        }
        for (int z = 1; z < 8; z *= 2)
            for (int j = 0; j < 8; j += 2 * z) {
                a[j] = add(a[j], a[j + z]);
                c[j] = add(c[j], c[j + z]);
            }
        for (int z = 4; z; z /= 2)
            for (int j = 0; j < z; ++j) {
                b[j] = add(b[j], b[j + z]);
                d[j] = add(d[j], d[j + z]);
            }
        ++rows;
        nominal += a[0] == line[1];
        backwards += b[0] == line[1];
        pairs += c[0] == line[1];
        aligned += d[0] == line[1];
        error = std::max(error, std::abs(exact - line[1]));
    }

    template <class T> void take(Output<T> &out, U8 byte, bool native, bool partial, int basis) {
        const T *v = out.pull(byte);
        if (native)
            std::memcpy(out.gold.data(), v, out.gold.size() * sizeof(T));
        for (size_t j = 0; j < out.gold.size(); ++j) {
            float x = float(v[j]);
            require(std::isfinite(x) || (partial && j % 130 == 0 && x == -INFINITY),
                    "diagnostic nonfinite");
            auto &bucket = partial ? (j % 130 == 0 ? m : (j % 130 == 1 ? den : o))
                                   : (sizeof(T) == 1 ? codes : scales);
            bucket.add(float(out.gold[j]), x);
        }
        if constexpr (sizeof(T) > 1) {
            if (partial && basis >= 0)
                for (int i = 0; i < Heads * Rows; ++i)
                    test(v + i * 130, basis + ((i % 32) >> 2) + 1);
        }
    }
};

static void inspect_rounds(Bench &t, int s, bool basis) {
    t.b.set(s, !basis && s == 34843);
    if (basis) {
        require(s + Rows <= 32, "one-tile probe");
        for (auto &layer : t.layers) {
            auto rv = layer->v.host, bv = layer->vb.host;
            for (int h = 0; h < Kv; ++h)
                for (int k = 0; k < s + Rows; ++k) {
                    auto *p = k < s ? rv.data() + (h * Slots + k) * Dim
                                    : bv.data() + ((k - s) * Kv + h) * Dim;
                    std::fill_n(p, 32, 0.f);
                    p[k] = 1.f;
                }
            layer->v.gpu.upload(rv);
            layer->vb.gpu.upload(bv);
        }
    }
    for (int i = 0; i < int(t.graphs.size()); ++i) {
        Report report;
        auto capture = [&](U8 byte) {
            for (auto &l : t.layers) {
                l->part.fill(byte);
                l->packed.fill(byte);
                l->scales.fill(byte);
            }
            t.b.q.ext_oneapi_graph(t.graphs[i]);
            t.b.q.wait_and_throw();
        };
        capture(0x5a);
        for (auto &l : t.layers) {
            report.take(l->part, 0x5a, !i, true, basis ? s : -1);
            report.take(l->packed, 0x5a, !i, false, -1);
            report.take(l->scales, 0x5a, !i, false, -1);
        }
        if (s == 1 && basis) {
            const float *p = t.layers[0]->part.copy.data() + Output<float>::Pad + 4030;
            std::printf("witness %d", i - 1);
            for (int j = 0; j < 11; ++j)
                std::printf(" %.9g", p[j]);
            std::printf("\n");
        }
        capture(0xa5);
        for (auto &l : t.layers) {
            auto same = [](auto &out) {
                auto first = out.copy;
                const auto *p = out.pull(0xa5);
                require(!std::memcmp(p, first.data() + 256 / sizeof(*p),
                                     out.gold.size() * sizeof(*p)), "repeat differs");
            };
            same(l->part);
            same(l->packed);
            same(l->scales);
        }
        std::printf("scan %d %d %d", s, int(basis), i - 1);
        for (auto item : {report.m, report.den, report.o, report.codes, report.scales})
            std::printf(" %ld %.10g", item.n, item.max_abs);
        std::printf(" %ld %ld %ld %ld %ld %.10g\n", report.rows, report.nominal, report.backwards,
                    report.pairs, report.aligned, report.error);
        std::fflush(stdout);
    }
}
