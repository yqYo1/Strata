// Host audit only. Inputs are the rounded periodic cases from reference.inc.
namespace index_audit {
using Wide = __int128;
constexpr int period = 257;
constexpr int limit = 2051;

int64_t units(float value) {
    const double scaled = std::ldexp(double(value), 28);
    check(std::isfinite(scaled) && std::abs(scaled) <= (1 << 28) &&
          scaled == std::trunc(scaled), "non-grid operand");
    return int64_t(scaled);
}

Wide exact_score(const float* query, const float* key) {
    Wide total = 0;
    for (int h = 0; h < 4; ++h) {
        Wide dot = 0;
        for (int j = 0; j < 128; ++j)
            dot += units(query[h * 128 + j]) * units(key[j]);
        if (dot > 0) total += dot;
    }
    return total;
}

// Reference uses per-block scores, at most four cells each. Force only the
// incomplete tail, which has a 1e9 bonus. Score ties use the lowest IDs.
template<class Read>
std::vector<int> ranked(int cells, Read read) {
    const int blocks = cells / 4;
    std::vector<int> ids, order(blocks);
    for (int i = blocks * 4; i < cells; ++i) ids.push_back(i);
    for (int i = 0; i < blocks; ++i) order[i] = i;
    const int need = (limit - int(ids.size()) + 3) / 4;
    std::partial_sort(order.begin(), order.begin() + need, order.end(), [&](int a, int b) {
        return read(a) == read(b) ? a < b : read(a) > read(b);
    });
    for (int i = 0; i < need; ++i)
        for (int j = 0; j < 4 && ids.size() < limit; ++j)
            ids.push_back(order[i] * 4 + j);
    std::sort(ids.begin(), ids.end());
    check(ids.size() == limit, "host rank width");
    return ids;
}

void audit(const Data& data, int length, int stride, int mode,
           const std::vector<float>& scores, const std::vector<int32_t>& ids) {
    int affected = 0, added = 0, nonuniform = 0, edge = 0, first = -1;
    const int prefix = (length - 255) / 4 / 128 * 128;
    double peak = 0, gap = 0;
    for (int i = 0; i < 256; ++i) {
        const int cells = length - 255 + i;
        auto row = scores.data() + size_t(i) * stride;
        auto got = ids.data() + size_t(i) * limit;
        std::array<Wide, period> exact;
        for (int k = 0; k < period; ++k)
            exact[k] = exact_score(data.queries.data() + i * 512, data.keys.data() + k * 128);
        for (int b = 0; b < cells / 4; ++b) {
            if (row[b] != row[b % period]) {
                ++nonuniform;
                if (b >= prefix) ++edge;
            }
            double gold = std::ldexp(double(exact[b % period]), -56);
            peak = std::max(peak, std::abs(gold - row[b]));
        }
        check(cells % 4 == 0 || row[cells / 4] == 1.e9f, "forced tail");
        auto host = ranked(cells, [&](int b) { return row[b]; });
        check(std::equal(host.begin(), host.end(), got), "GPU selector disagrees with score order");
        auto truth = ranked(cells, [&](int b) { return exact[b % period]; });
        if (host == truth) continue;
        ++affected;
        if (first < 0) first = i;
        std::vector<int> lost, extra;
        std::set_difference(truth.begin(), truth.end(), host.begin(), host.end(), std::back_inserter(lost));
        std::set_difference(host.begin(), host.end(), truth.begin(), truth.end(), std::back_inserter(extra));
        check(!lost.empty() && lost.size() == extra.size(), "size mismatch");
        if (i == first) {
            int a = lost.front() / 4, b = extra.front() / 4;
            std::printf("witness %d %d q=%d blocks=%d,%d scores=%.9g,%.9g exact_gap=%.12g\n",
                        length, mode, i, a, b, row[a], row[b],
                        std::ldexp(double(exact[a % period] - exact[b % period]), -56));
        }
        added += int(extra.size());
        Wide worst_in = exact[extra.front() / 4 % period], best_out = 0;
        for (int t : extra) worst_in = std::min(worst_in, exact[t / 4 % period]);
        for (int t : lost) best_out = std::max(best_out, exact[t / 4 % period]);
        const double delta = std::ldexp(double(best_out - worst_in), -56);
        check(delta >= 0 && delta <= 2 * peak + 1.e-14, "unexplained rank inversion");
        gap = std::max(gap, delta);
    }
    std::printf("audit cells=%d mode=%d affected=%d added=%d first=%d nonuniform=%d edge=%d peak=%.12g gap=%.12g\n",
                length, mode, affected, added, first, nonuniform, edge, peak, gap);
}
} // namespace index_audit
