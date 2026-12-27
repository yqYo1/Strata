"""Estimate the cost of the last DF2 row at an unchanged committed prefix."""

from dataclasses import dataclass
from itertools import groupby
from math import isfinite, prod
import re
from statistics import mean, median


@dataclass(frozen=True)
class Window:
    pos: int
    requested: int
    width: int
    matched: int
    accepted: int
    advance: int
    eos: int
    extended: int
    high: int
    limit: int
    pending: int
    misses: int
    entries: int
    resident: int
    apply: float
    verify: float
    commit: float
    draft: float
    after: float
    reach: float
    host: float
    stage: float
    probabilities: tuple
    sequence: bytes
    full_eos: int

    @property
    def total(self):
        return self.apply + self.verify + self.commit + self.draft + self.after

    @property
    def other_verify(self):
        # G25 counts first-layer gather_batch in both ms_pool and ms_host.
        # Partition by wait and the full doorbell callback, including PLE.
        return self.verify - self.reach - self.host

    def validate_timers(self, i, check):
        times = (
            self.apply,
            self.verify,
            self.commit,
            self.draft,
            self.after,
            self.reach,
            self.host,
            self.stage,
        )
        check(
            all(isfinite(v) and v >= 0 for v in times) and self.verify > 0, ("verifier intervals", i, times)
        )
        # Stage includes PLE and initial staging. It can overlap the
        # callback but neither one can overlap the GPU-reach polling loop.
        check(
            min(self.other_verify, self.verify - self.reach - self.stage) >= -1e-6,
            ("verifier containment", i, times),
        )

    def key(self):
        # The paired arms override exchange and keep-first independently
        # of the recent-hit classification, so 'high' need not match.
        return (
            self.pos,
            self.requested,
            self.advance,
            self.eos,
            self.extended,
            self.sequence,
            self.probabilities,
        )

    @property
    def last_p(self):
        return self.probabilities[self.requested - 2] if self.requested > 1 else 0.0

    @property
    def chain(self):
        return prod(self.probabilities[: self.requested - 1]) if self.requested > 1 else 0.0

    def threshold_width(self):
        # G25 window_rule.hpp multiplies the exact binary32 probabilities
        # in binary64 from left to right before applying the 0.4 threshold.
        width, confidence = 1, 1.0
        for value in self.probabilities:
            confidence *= value
            if confidence < 0.4:
                break
            width += 1
        return width

    def marginal_hit(self):
        # The bonus token after all matches cannot follow EOS.
        return self.width == self.requested and self.matched + 1 == self.width and self.full_eos == 0


def read(data, result, mode, check):
    def parse(payload):
        col = payload.split()
        check(len(col) == 31 and re.fullmatch(rb"[0-9a-f]{16}", col[29]), "price fields")
        return Window(
            *map(int, col[:14]),
            *(int(s) / 1e6 for s in col[14:19]),
            *map(float, col[19:22]),
            tuple(float.fromhex(x.decode()) for x in col[22:29]),
            col[29],
            int(col[30]),
        )

    end = re.findall(rb"^ROWPRICEEND (.+)$", data, re.M)
    w = list(map(parse, re.findall(rb"^ROWPRICE (.+)$", data, re.M)))
    if mode == 0:
        check(not end and not w, "inactive observer")
        return []
    n = len(w)
    check(data.count(b"ROWPRICE ") == n and data.count(b"ROWPRICEEND ") == 1, "unparsed observer lines")
    check(0 < n <= 8192 and end == [f"{mode} {n} 0".encode()], "observer coverage")
    pos = result["prompt_tokens"] - 1
    for i, x in enumerate(w):
        cap = x.requested - int(mode >= 2 and x.requested >= 3)
        ceiling = min(cap - 1, x.matched)
        check(
            x.pos == pos
            and x.eos == int(i + 1 == n)
            and 1 <= x.requested <= 8
            and x.width == (cap if mode == 3 else x.requested)
            and 0 <= x.matched < x.width
            and 1 <= x.advance <= cap
            and x.advance - 1 <= x.accepted <= ceiling
            and (x.advance == x.accepted + 1 == ceiling + 1 or x.eos and x.advance == x.accepted),
            ("prefix shape", i),
        )
        if x.width < x.requested:
            check(mode == 3 and x.full_eos == -1, "absent full row")
        else:
            stop = x.full_eos
            check(
                0 <= stop <= x.matched + 1
                and (
                    (stop == 0 and not x.eos)
                    or (stop == x.advance and x.eos and x.accepted == min(stop, ceiling))
                    or (mode == 2 and stop == x.width >= 3 and not x.eos and x.matched == x.width - 1)
                ),
                ("uncensored stop", i),
            )
        check(
            x.high in (0, 1)
            and (not x.extended or x.extended == 1 and x.width == 2)
            and all(isfinite(v) and 0 <= v <= 1 for v in x.probabilities)
            and (i > 0 or (x.width == 1 and not any(x.probabilities)))
            and (i == 0 or any(x.probabilities)),
            ("draft data", i),
        )
        recent = w[max(0, i - 16) : i]
        hits = sum(item.accepted for item in recent)
        proposals = sum(item.width - 1 for item in recent)
        hot = len(recent) >= 8 and hits >= 4 * len(recent) and hits * 20 >= 17 * proposals
        check(hot == bool(x.high), ("prior acceptance history", i))
        natural = x.threshold_width()
        check(
            x.requested == natural + x.extended
            and x.extended == int(i > 0 and natural == 1 and (mode >= 2 or not x.high)),
            ("threshold / first-row rule", i),
        )
        check(
            0 <= x.misses <= x.entries
            and x.resident >= 0
            and 0 <= x.pending
            and 0 <= x.limit
            and (mode == 1 or x.limit == x.pending == 0),
            ("placement", i),
        )
        x.validate_timers(i, check)
        pos += x.advance
    excess = [x.stage - x.other_verify for x in w]
    peak = max(range(n), key=excess.__getitem__)
    print(
        "verify partition ms",
        mode,
        n,
        "reach host rest",
        *(sum(getattr(x, name) for x in w) for name in ("reach", "host", "other_verify")),
        "overlapping stage tag",
        sum(x.stage for x in w),
        "prior check failures",
        sum(d > 0.01 for d in excess),
        "peak index excess",
        peak,
        excess[peak],
        flush=True,
    )
    check(
        sum(x.width - 1 for x in w) == result["drafts_offered"]
        and sum(x.accepted for x in w) == result["drafts_accepted"]
        and sum(x.advance for x in w) == result["engine_generated"],
        "engine totals",
    )

    (match,) = re.findall(
        rb"^strata decode timing: (\d+) windows, .*?verify ([\d.]+) \(GPU-reach wait ([\d.]+)"
        rb" \+ per-layer host ([\d.]+) .*? \+ stage ([\d.]+)\) \+ commit/emit ([\d.]+) "
        rb"\+ draft ([\d.]+);",
        data,
        re.M,
    )
    check(n == int(match[0]), "timing coverage")
    for name, reported in zip(("verify", "reach", "host", "stage", "commit", "draft"), match[1:]):
        check(abs(mean(getattr(x, name) for x in w) - float(reported)) <= 0.0051, name)
    (cpu,) = re.findall(
        rb"per layer-window: CPU experts ([\d.]+) \(([\d.]+) entries\), VRAM hits ([\d.]+), PCIe ([\d.]+)",
        data,
    )
    check(float(cpu[3]) == 0.0, "static CPU routing")
    for key, value in zip(("misses", "entries", "resident"), cpu[:3], strict=True):
        check(
            abs(sum(getattr(x, key) for x in w) / (40 * n) - float(value)) <= 0.0051, ("engine load", key)
        )
    residual = result["decode_ms"] - sum(x.total for x in w)
    print("price total", mode, n, result["decode_ms"], "outside intervals", residual, flush=True)
    check(-1 <= residual <= 1 + 0.01 * result["decode_ms"], "disjoint timer residual")
    return w


def cells(rows, key):
    for label, group in groupby(sorted(rows, key=key), key):
        yield label, list(group)


def measured(w, check):
    # Drop the first occurrence of each width and the immediately following
    # window for graph capture and deferred work.
    seen = set()
    out = set()
    previous = False
    for i, x in enumerate(w):
        first = x.width not in seen
        if i >= 32 and not first and not previous and not x.eos:
            out.add(i)
        previous = first
        seen.add(x.width)
    check(len(out) >= 0.80 * len(w), "too few warm observations")
    return out


def band(x):
    if x.requested < 3:
        return -1
    return sum(x.chain >= p for p in (0.40, 0.48, 0.56, 0.65))


def temporal(w, included, check):
    # Disjoint consecutive stretches of sixteen complete windows.
    # Do not create neighbors by splicing across a graph capture.
    def quantities(samples):
        n = len(samples)
        offered = sum(x.width - 1 for x in samples)
        advance = sum(x.advance for x in samples)
        wall = sum(x.total for x in samples)
        hits = sum(x.accepted for x in samples)
        check(n + hits == advance and 0 <= hits <= offered, "nonterminal block accounting")
        return (advance / n, wall / n, wall / advance, offered / n, hits / offered if offered else None)

    def past(a, b):
        return [w[i] for i in range(a, b) if i in included]

    forecast = []
    for i in range(48, len(w) - 15, 16):
        recent, future = past(i - 16, i), past(i, i + 16)
        if len(recent) == len(future) == 16:
            forecast.append((quantities(past(0, i)), quantities(recent), quantities(future)))
    check(len(forecast) >= 8, "insufficient chronological blocks")
    for j, name in enumerate(("advance", "ms", "ms_per_token", "proposals", "acceptance")):
        valid = [(a[j], b[j], c[j]) for a, b, c in forecast if None not in (a[j], b[j], c[j])]
        if not valid:
            print("forecast", name, None, flush=True)
            continue
        # Use all preceding warm observations, never the request-level
        # mean computed with the target interval included.
        # Shrink the last-16 estimate halfway to the expanding
        # reference. Both are causal and deliberately overlap.
        errors = [(a - y, b - y, 0.5 * (a + b) - y) for a, b, y in valid]
        absolute = [sum(map(abs, col)) for col in zip(*errors, strict=True)]
        squared = [sum(v * v for v in col) for col in zip(*errors, strict=True)]
        print(
            "forecast",
            name,
            len(valid),
            "expanding/16/shrunk SAE/SSE",
            absolute,
            squared,
            "largest shift",
            max(abs(b - c) for _, b, c in valid),
            flush=True,
        )


def histories(w, selection, check):
    # Observe a depth j only if it was offered. An earlier mismatch
    # makes the marginal gain zero. It says nothing about whether the
    # isolated token would have been correct after a different prefix.
    # Score chronologically against a running mean of previous offers.
    by_width = [0] * 9
    by_commit = [0] * 9
    probes = 0
    warm = set(selection)
    for i in warm:
        x = w[i]
        by_width[x.width] += 1
        by_commit[x.advance] += 1
        probes += x.width == 8 and x.advance == 8
    check(probes == by_commit[8] <= by_width[8], "full width histogram")
    print(
        "warm offered widths / committed length 1-8 and ceiling hits",
        by_width[1:],
        by_commit[1:],
        probes,
        flush=True,
    )
    for j in range(1, 8):
        outcomes = []
        seen = correct = forced = p_reached = n = past = 0
        totals = [0.0] * 6
        expected = 0.0
        for i, x in enumerate(w):
            if x.eos or x.width <= j:
                continue
            y = int(x.accepted >= j)
            chain = prod(x.probabilities[:j])
            if i in warm and seen >= 64:
                correct += y
                forced += x.extended
                p_reached += x.matched >= j - 1
                n += 1
                prior = past / seen
                recent = sum(outcomes[-16:]) / 16
                shrink = (prior + recent) * 0.5
                adjusted = min(1.0, chain * (past + 16) / (expected + 16))
                for slot, pred in enumerate(
                    (prior, recent, sum(outcomes[-64:]) / 64, chain, shrink, adjusted)
                ):
                    totals[slot] += (pred - y) ** 2
            outcomes.append(y)
            expected += chain
            past += y
            seen += 1
        check(0 <= correct <= p_reached <= n <= seen and 0 <= forced <= n, "depth outcomes")
        print(
            "depth",
            j,
            "observed",
            seen,
            "scored",
            n,
            "forced",
            forced,
            "reached",
            p_reached,
            "hits",
            correct,
            "brier sums expanding/16/64/chain/shrunk/calibrated",
            totals,
            flush=True,
        )


def last_row_screen(w, usable, check):
    # This scores a one-row decision without changing the real prefix.
    # The cost contrast is observational in auto mode. It is not the
    # treatment effect of the static paired trials.
    count = [0] * 9
    cost = [0.0] * 9
    hits = [0] * 9
    expected = [0.0] * 9
    tokens = 0
    selected = []
    for i, x in enumerate(w):
        if x.eos:
            break
        width = x.width
        check(width == x.requested, "natural width required")
        if (
            i in usable
            and width >= 3
            and not x.high
            and count[width] >= 32
            and count[width - 1] >= 32
            and tokens
        ):
            average = sum(cost) / tokens
            marginal = cost[width] / count[width] - cost[width - 1] / count[width - 1]
            calibrated = min(1.0, x.chain * (hits[width] + 16) / (expected[width] + 16))
            selected.append(
                (
                    width,
                    calibrated * average < marginal,
                    x.marginal_hit(),
                    calibrated,
                    x.chain,
                    average,
                    marginal,
                )
            )
        for j in range(2, width + 1):
            hits[j] += x.accepted >= j - 1
            expected[j] += prod(x.probabilities[: j - 1])
        if i in usable and not x.high:
            tokens += x.advance
            count[width] += 1
            cost[width] += x.total
    for label, group in cells(selected, lambda row: (row[0], int(row[1]))):
        # A missed opportunity costs one output at the observed average.
        # Keep its value separate from the estimated cost of the row.
        print(
            "shadow width/drop",
            label,
            len(group),
            sum(row[2] for row in group),
            "expected raw missed-ms marginal-ms",
            *(sum(row[j] for row in group) for j in (3, 4)),
            sum(row[2] * row[5] for row in group),
            sum(row[6] for row in group),
            flush=True,
        )


def calibrate(w, check):
    usable = measured(w, check)
    histories(w, usable, check)
    temporal(w, usable, check)
    last_row_screen(w, usable, check)
    selection = [x for i, x in enumerate(w) if i in usable]
    cost = sum(x.total for x in selection) / sum(x.advance for x in selection)
    for label, sample in cells(selection, lambda x: (x.requested, band(x))):
        width = label[0]
        attempts = len(sample)
        # A prefix failure is a miss for the marginal decision but is
        # censored for calibration of the last proposal *conditional* on it.
        reached = [x for x in sample if width > 1 and x.matched >= width - 2]
        hits = sum(x.marginal_hit() for x in reached)
        print(
            "natural",
            label,
            attempts,
            len(reached),
            hits,
            sum(x.last_p for x in reached),
            sum(x.chain for x in sample),
            sum(x.total for x in sample),
            flush=True,
        )
    return cost


def pair(full, short, check):
    check(len(full) == len(short), "window count changed")
    for i, (a, b) in enumerate(zip(full, short)):
        check(
            a.key() == b.key()
            and a.accepted == b.accepted
            and b.matched == min(a.matched, b.width - 1)
            and a.width - b.width == int(a.requested >= 3),
            ("unmatched window", i),
        )
    active = measured(full, check) & measured(short, check)
    first_eos = next(i for i, x in enumerate(full) if x.full_eos > 0)
    terminal = full[first_eos]
    print(
        "full terminal row and width",
        terminal.full_eos,
        terminal.width,
        "draft match" if terminal.full_eos <= terminal.matched else "bonus",
        flush=True,
    )
    # If a full-width last row contains EOS the matched replays may
    # continue beyond it. Never attribute a later row to a natural request.
    print("first full stop / emitted stop", first_eos, len(full) - 1, flush=True)
    active = {i for i in active if i < first_eos}
    check(len(active) >= 0.80 * len(full), "censored suffix")
    sample = [(full[i], short[i]) for i in sorted(active)]
    # Adjacent observations overlap. These are conditional diagnostic
    # averages. Do not add next-window deltas to the sum of all windows.
    adjacent = [(full[i], full[i + 1], short[i + 1]) for i in sorted(active) if i + 1 in active]
    for label, group in cells(adjacent, lambda r: (r[0].requested, r[1].requested)):
        print(
            "lag",
            label,
            len(group),
            mean(a.total - b.total for _, a, b in group),
            mean(a.verify - b.verify for _, a, b in group),
            flush=True,
        )
    for label, group in cells(sample, lambda ab: ab[0].requested):
        delta = [a.total - b.total for a, b in group]
        print(
            "paired",
            label,
            len(group),
            sum(a.marginal_hit() for a, _ in group),
            "mean median ms",
            mean(delta),
            median(delta),
            "parts",
            {
                name: mean(getattr(a, name) - getattr(b, name) for a, b in group)
                for name in (
                    "apply",
                    "verify",
                    "commit",
                    "draft",
                    "after",
                    "reach",
                    "host",
                    "other_verify",
                    "misses",
                    "entries",
                    "resident",
                )
            },
            flush=True,
        )
    for label, group in cells(sample, lambda ab: (ab[0].requested, band(ab[0]))):
        if label[0] >= 3:
            print(
                "band",
                label,
                len(group),
                sum(a.marginal_hit() for a, _ in group),
                sum(a.total - b.total for a, b in group),
                flush=True,
            )
    return sample
