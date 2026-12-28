"""Link only generate.cpp for a serial, decode-only grouped exchange test."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_pp"))
import pp_link
import verified_generator
from pp_link import ROOT, public, check
import dual_unit as unit
from run import LOCK

GEN = public.build.GEN
HEADER = HERE / "ramp.hpp"
FILES = pp_link.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (__file__, verified_generator.__file__, pp_link.__file__, HEADER)
)


def render():
    text = verified_generator.read(FILES)

    def replace(old, new):
        nonlocal text
        check(text.count(old) == 1, "TG generator: " + old)
        text = text.replace(old, new)

    key = "        const int64_t input_output_limit ="
    replace(
        key,
        r"""        const int row_ramp = row_tg::admission::research_mode();
        if (row_ramp && (!row_full_context || fixed_interval || fixed_cap || fixed_decay ||
            o.adapt_async || o.adapt_every<=0 || o.adapt_swaps<48 || sycl_mirror_adapt() ||
            std::getenv("STRATA_ROW_GROUPED_SLOTS") || std::getenv("STRATA_ROW_POLICY")))
            throw std::logic_error("TG cache test requires the public automatic policy");
        if (std::getenv("STRATA_TG_RAMP"))
            std::fprintf(stderr,"ROWRAMPSTART %d\n",row_ramp);
"""
        + key,
    )
    replace(
        "int limit = -1, bool grouped = false) -> bool { if (limit <",
        "int limit = -1, bool grouped = false, int ramp = 0) -> bool { if (limit <",
    )
    key = "            if ((int) swaps.size() > limit) swaps.resize((size_t) limit);"
    # The 16 is the original window budget. The adapter may extend the
    # original sorted list up to 48, within the unchanged 96-slot capacity.
    replace(
        key,
        r"""            if (ramp) {
                if (!grouped || limit != 16 ||
                    !row_tg::admission::select(swaps,usage_snap,ramp)) return false;
                if (std::getenv("STRATA_QWEN4_DECODE_ROUTES"))
                    std::fprintf(stderr,"ROWRAMP %d %zu\n",ramp,swaps.size());
            } else if ((int) swaps.size() > limit) swaps.resize((size_t) limit);""",
    )
    # read_from is final here, including any forced prefix reread.
    key = "             const bool probe_prefix="
    replace(
        key,
        r"""             const auto row_admit = row_tg::admission::choose(row_ramp, row_policy.automatic, read_from > 0);
             if (std::getenv("STRATA_QWEN4_DECODE_ROUTES"))
                 std::fprintf(stderr,"ROWREGIME %lld %d %d\n",(long long)read_from,
                              row_admit.promotion, int(row_admit.retain));
"""
        + key,
    )
    replace(
        "const float decay=row_policy.decode_decay(o.adapt_decay,fixed_decay);",
        """const float decay = row_admit.retain && !fixed_decay && !row_policy.high &&
                        row_policy.windows < 16 ? 0.98f : row_policy.decode_decay(o.adapt_decay,fixed_decay);""",
    )
    replace(
        "else adapt_thr = std::thread([&, row_limit, u = std::move(usnap)] {",
        """else adapt_thr = std::thread([&, row_limit,
                        ramp=(row_policy.automatic && !row_policy.high ? row_admit.promotion : 0),
                        u = std::move(usnap)] {""",
    )
    replace(
        "adapt_ok = adapt(u, row_limit, row_policy.automatic);",
        "adapt_ok = adapt(u, row_limit, row_policy.automatic, ramp);",
    )
    return '#include "' + str(HEADER) + '"\n' + text


def identity(work, revision, products):
    unit.identity(work, revision, products, FILES)
    check(render() == (work / GEN.name).read_text(), "TG generator content")


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        unit.relink(GEN, render, "strata-tg-ramp-gen-")
