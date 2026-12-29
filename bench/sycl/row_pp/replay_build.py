"""Relink the exact short-PP segment controller with an independent product check."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import suffix_build as entry
import dual_unit as unit
import pp_link
from dual_unit import LOCK, ROOT, check

HEADER = HERE / "product_replay.inc"
FILES = tuple(dict.fromkeys(pp_link.FILES + entry.FILES)) + tuple(
    str(p.resolve().relative_to(ROOT))
    for p in (Path(__file__), HEADER, HERE / "bridge.inc", HERE / "spans.hpp")
)


def once(text, key, change):
    check(text.count(key) == 1, f"short probe anchor {key!r}")
    return text.replace(key, change)


# The two-chunk controller and loan-size control from 13c8a67447.
# Keep the entire generated entry point identical, including the existing
# label reader, but reject the single-chunk arm inside this PP observer.
DECL = """        // Plan and execute the same PP segment. Do not resize the
        // verifier, the tap ring, long-input subchunks or the TG cache.
        const int short_prefill = [&]() -> int {
            const char* value=std::getenv("STRATA_ROW_PP_SUFFIX");
            if (!value || std::string(value)=="0") return 0;
            if (value[0]<'1' || value[0]>'3' || value[1] || !row_engine::active() ||
                o.prefill_chunk!=2048 || !pf_borrow || multi_gpu || kvg.on ||
                o.batch!=0 || o.ep_device>=0 || o.pipeline_windows>0 ||
                !use_df2 || !qwen4_draft)
                throw std::logic_error("short PP unsupported configuration");
            return value[0]-'0';
        }();
        const int64_t prefill_segment_floor = short_prefill ? 1024 : 0;
"""

# Both arms still have to qualify for the existing two-chunk route.
# Only the selected segment may request the larger workspace. Its logical
# row count, checkpoint horizon, KV state, taps and TG layout are unchanged.
SLOT_COUNT = "            const int64_t k = cache_slots_for(*p.cache, bytes_out);"
SINGLE = """            if (short_prefill >= 2 && tokens > 1024 && tokens <= 2048) {
                if (W != tokens || T_c != 1024) return false;
                const uint64_t larger = strata::prefill::Prefill::qwen4_layer_major_bytes_needed(
                    g, *p.ses, 2048, W, p.sp->src_present());
                if (larger < bytes_out || larger > max_bytes) return false;
                bytes_out = larger;
                // Mode 3 borrows the same suffix but runs the original two chunks.
                if (short_prefill == 2) T_c = 2048;
            }
"""


def generator():
    src = once(entry.render(), entry.DECL, DECL)
    src = once(src, SLOT_COUNT, SINGLE + SLOT_COUNT)
    check(
        sha256(src.encode()).hexdigest()
        == "fa3035cab8d3eab64fa530c7a20ce87c9d4d2a27080373afe43c3471ec596501",
        "13c8a67447 segment gate",
    )
    return src


def render():
    src = (unit.BASE / "sweep.cpp").read_text()
    check(
        sha256(src.encode()).hexdigest()
        == "1333c50c16891935c8e4562ce90c654d5f9737143c724eb8a63cf387e9ed1d82",
        "dual-format sweep",
    )
    src = once(
        src, "struct Sweep {", '#include "late_prefill.hpp"\nstruct Sweep {\n    ProductReplay replay;'
    )
    src = once(src, "owned.reserve(9);", "owned.reserve(20);")
    at = "        if(mode==3 || planes==8)"
    src = once(src, at, "        replay.init(*this);\n" + at)
    at = "    s.layer=layer;"
    src = once(src, at, at + "\n    s.replay.snapshot(s,x);")
    at = "    pp::accumulate<4>(q,rows,s.links,dw,y,acc);"
    src = once(
        src,
        at,
        "    s.replay.before(s,first,rows,g,ids,tok,weight,acc);\n"
        + at
        + "\n    s.replay.after(s,first,rows,g,dt,dw,y,acc);",
    )
    at = "    s.q.memcpy(&bad,s.bad,4).wait_and_throw();"
    return once(src, at, at + "\n    s.replay.report(s);")


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    check((unit.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA], "pinned attention")


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "separate observer")
    unit.identity(work, revision, products, FILES)
    check(
        (work / "sweep.cpp").read_text() == render()
        and (work / "late_prefill.hpp").read_text() == HEADER.read_text()
        and (work / entry.GEN.name).read_text() == generator(),
        "shadow source",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        generator()
        render()
        entry.label_reader_check()
        pp_link.relink(render, "strata-row-oracle-", sweep_header=HEADER.read_text, entry_render=generator)
        validate()
