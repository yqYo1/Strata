// Offline replay of the public, serial row-v1 equal-stride TG swap groups.
// A proposed change never mutates the worker or accesses future choices.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr int layers = 40, experts = 256, keys = layers * experts;
using Seen = std::bitset<keys>;
using Heat = std::array<float, keys>;
using Swap = std::pair<int, int>;
struct Step {
    int width{}, limit{};
    std::vector<int> route;
    std::vector<Swap> changes;
};
struct Trace {
    Seen resident;
    Heat prior{};
    std::vector<Step> steps;
};

void require(bool ok, const char *reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
int number(int low, int high) {
    int32_t v;
    require(std::fread(&v, sizeof(v), 1, stdin) == 1 && low <= v && v <= high, "packet");
    return v;
}
int bytes(int key) { return key < 5 * experts ? 1677312 : 1939456; }

Trace receive(bool extended, bool more = false) {
    Trace d;
    for (int i = 0; i < keys; ++i)
        d.prior[i] = float(number(0, 3));
    for (int l = 0; l < layers; ++l) {
        int n = 0;
        for (int j = 0; j < experts; ++j)
            n += int(d.prior[l * experts + j]);
        require(n == 24, "three verified PP rows");
    }
    for (int i = 0; i < keys; ++i)
        d.resident.set(i, number(0, 1) != 0);
    require(d.resident.count() == 2018, "slots");
    d.steps.resize(number(16, 4096));
    int index = 0;
    for (auto &s : d.steps) {
        ++index;
        s.width = number(1, 8);
        number(0, s.width - 1); // accepted, verified by demand.pack
        s.limit = number(0, 96);
        // This experiment covers only the two low-acceptance traces.
        require(s.limit == (index % 4 == 0 ? 16 : 0), "unexpected exchange schedule");
        s.route.resize(layers * 8 * s.width);
        for (auto &entry : s.route)
            entry = number(0, 511);
        s.changes.resize(number(0, extended && s.limit ? 48 : s.limit));
        for (auto &[up, down] : s.changes) {
            up = number(0, keys - 1);
            down = number(0, keys - 1);
            require(bytes(up) == bytes(down), "reference strides");
        }
    }
    if (!more)
        require(std::getc(stdin) == EOF && !std::ferror(stdin), "packet end");
    return d;
}

struct Observation {
    int hits = 0, misses = 0, jobs = 0, passes = 0, applied = 0, moved = 0, rounds = 0, split = 0, peak = 0;
    long long host = 0, h2d = 0;
    void emit(int weight, int extra, int floor, int n) const {
        std::printf("replay %d %d %d %d %d %d %d %d %lld %d %d %lld %d %d %d\n", weight, extra, floor, n,
                    hits, misses, jobs, passes, host, moved, applied, h2d, rounds, split, peak);
    }
};

struct Candidate {
    float gain;
    int in, out;
};

// Match the live sort order and tie handling before filtering anything.
// The two layout classes are [0,5) and [5,40). Usage is decayed only
// after we have read this period's scores.
std::vector<Candidate> choices(const Seen &owner, const Heat &history) {
    std::vector<Candidate> out;
    std::vector<std::pair<float, int>> hot, cold;
    for (int start : {0, 5 * experts}) {
        hot.clear();
        cold.clear();
        for (int k = start; k < (start == 0 ? 5 * experts : keys); ++k) {
            if (owner[k])
                cold.emplace_back(history[k], k);
            else if (history[k] >= 2.f)
                hot.emplace_back(history[k], k);
        }
        if (hot.empty() || cold.empty())
            continue;
        auto desc = [](const auto &a, const auto &b) { return a.first > b.first; };
        auto asc = [](const auto &a, const auto &b) { return a.first < b.first; };
        const auto n = std::min(hot.size(), cold.size());
        std::sort(hot.begin(), hot.end(), desc);
        std::partial_sort(cold.begin(), cold.begin() + n, cold.end(), asc);
        for (size_t i = 0; i < n; ++i) {
            if (hot[i].first < cold[i].first + 1.5f)
                break;
            out.push_back({hot[i].first - cold[i].first, hot[i].second, cold[i].second});
        }
    }
    std::sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.gain > b.gain; });
    return out;
}

bool allow(float hot, float cold, int half_steps) {
    // Evidence margin only. Correlated expert visits are not Poisson samples.
    const float g = hot - cold;
    return !half_steps || 4.f * g * g >= float(half_steps * half_steps) * (hot + cold);
}

struct Carry {
    Seen resident;
    Heat history;
};

void simulate(const Trace &d, int weight, int extra, int floor, bool live = false, Carry *state = nullptr,
              int parent = -1, int initial = 700, int settled = 980) {
    const bool retry = parent >= 0;
    require(!retry || state, "uninitialized retry");
    const bool control = live || (!state && !weight && !extra && !floor);
    auto owner = retry ? state->resident : d.resident;
    auto history = retry ? state->history : d.prior;
    if (retry) {
        require(!control || owner == d.resident, "carried placement");
        // The verifier counts the three new PP rows one entry at a time.
        for (int k = 0; k < keys; ++k)
            for (int n = 0; n < int(d.prior[k]); ++n)
                history[k] += 1.f;
    }
    int w = 0;
    Observation o;
    for (const Step &s : d.steps) {
        ++w;
        for (int l = 0; l < layers; ++l) {
            int count[experts]{}, njobs = 0;
            for (int i = 0; i < s.width * 8; ++i) {
                const int code = s.route[l * s.width * 8 + i];
                const int e = code & 255, key = l * experts + e;
                const int prior = count[e]++;
                if (control)
                    require((code >> 8) == int(owner[key]), "control placement");
                if (!weight || !(prior & 1))
                    history[key] += 1.f;
                if (owner[key])
                    ++o.hits;
                else {
                    ++o.misses;
                    njobs += !prior;
                    if (!(prior & 1)) {
                        ++o.passes;
                        o.host += bytes(key);
                    }
                }
            }
            o.jobs += njobs;
            o.rounds += (njobs + 5) / 6;
            o.split += (njobs > 0 && njobs < 4);
        }
        if (s.limit) {
            const auto list = choices(owner, history);
            const int cap = extra ? 3 * s.limit : s.limit;
            int used = 0;
            for (size_t i = 0; i < list.size() && used < cap; ++i) {
                auto [gain, in, out] = list[i];
                const bool additional = i >= size_t(s.limit);
                if (additional && !extra)
                    break;
                if (!allow(history[in], history[out], additional ? extra : floor))
                    continue;
                if (control && (used >= int(s.changes.size()) || Swap{in, out} != s.changes[used])) {
                    std::fprintf(stderr, "window %d index %d selected %d %d gain %a\n", w, used, in, out,
                                 double(gain));
                    throw std::runtime_error("control proposal");
                }
                require(owner[out] && !owner[in] && bytes(out) == bytes(in), "same-stride exchange");
                owner.flip(in);
                owner.flip(out);
                o.h2d += bytes(in);
                ++used;
            }
            require(!control || used == int(s.changes.size()), "control count");
            require(owner.count() == 2018 && used <= cap, "residency");
            o.moved += used;
            if (w < int(d.steps.size()))
                o.applied += used;
            o.peak = std::max(o.peak, used);
            for (float &x : history)
                x *= float(w < 16 ? initial : settled) / 1000.f;
        }
        if (w == 16 || w == 64 || w == 128 || w == 256 || w == int(d.steps.size()))
            if (!state || retry)
                o.emit(retry ? parent : weight, extra, floor, w);
    }
    if (state) {
        require(!d.steps.back().limit && o.moved == o.applied, "pending swap");
        *state = {owner, history};
    }
}
} // namespace

int main(int argc, char **argv) try {
    // With a two-digit experiment code on stdin the packet contains the
    // live decisions for that policy. Negative one is the shadow collection.
    const bool retention = argc == 2 && !std::strcmp(argv[1], "retention");
    const bool pair = retention || (argc == 2 && !std::strcmp(argv[1], "pair"));
    require(argc == 1 || pair || (argc == 2 && !std::strcmp(argv[1], "live")), "launch");
    const int arm = argc == 1 ? -1 : number(0, 42);
    require(arm == -1 || arm == 0 || arm == 20 || arm == 22 || arm == 40 || arm == 42, "arm");
    const Trace d = receive(arm > 0, pair);
    if (pair) {
        const Trace repeat = receive(arm > 0);
        if (retention) {
            require(arm == 0, "unchanged live baseline");
            for (int first : {0, 42}) {
                Carry warm{};
                simulate(d, 0, first / 10, first % 10, first == 0, &warm);
                for (int second : {0, 20, 42}) {
                    for (int open : {700, 980}) {
                        for (int steady : {960, 980, 990, 995}) {
                            std::printf("decay %d %d %d %d\n", first, second, open, steady);
                            const bool baseline = first == 0 && second == 0 && open == 700 && steady == 980;
                            Carry copy = warm;
                            simulate(repeat, 0, second / 10, second % 10, baseline, &copy, first, open,
                                     steady);
                        }
                    }
                }
            }
            return 0;
        }
        for (int first : {0, 20, 22, 42, 40}) {
            Carry warm{};
            simulate(d, 0, first / 10, first % 10, first == arm, &warm);
            for (int second : {0, 20, 22, 42, 40}) {
                Carry copy = warm;
                simulate(repeat, 0, second / 10, second % 10, first == arm && second == arm, &copy, first);
            }
        }
        return 0;
    }
    if (arm >= 0) {
        simulate(d, 0, arm / 10, arm % 10, true);
        return 0;
    }
    for (int weight : {0, 1})
        for (int extra : {0, 2, 3, 4})
            for (int floor : {0, 1, 2})
                simulate(d, weight, extra, floor);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "ramp: %s\n", e.what());
    return 1;
}
