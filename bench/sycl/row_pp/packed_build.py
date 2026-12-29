"""Probe direct packed XMX per projection in original short Unbound prefill."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay_build as base
from replay_build import HEADER, LOCK, ROOT, check, entry, generator, once, pp_link, unit

FILES = base.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)

# The two independently selectable projections and their row reuse.
# A zero preserves the byte-plane implementation for that projection.
FIELDS = r"""
    int gate_reuse=0,down_reuse=0;
    int groups=0,gate_calls=0,down_calls=0,rows_seen=0,padded_rows=0;
    bool audit=false;
    void short_prefill_init() {
        const char* arm=std::getenv("STRATA_ROW_PP_PACKED");
        const char* check=std::getenv("STRATA_ROW_PP_PACKED_CHECK");
        const char* suffix=std::getenv("STRATA_ROW_PP_SUFFIX");
        if(!arm || *arm<'0' || *arm>'6' || arm[1] ||
           !check || (*check!='0' && *check!='1') || check[1] ||
           !suffix || std::string(suffix)!="3" || format.mixed || !q.is_in_order() ||
           n<=1024 || n>2048 || mode!=5 || planes!=7 || profile || check_copy)
            throw std::runtime_error("packed PP geometry");
        constexpr int pairs[][2]={{0,0},{2,0},{0,2},{2,2},{4,2},{2,4},{4,4}};
        gate_reuse=pairs[*arm-'0'][0];
        down_reuse=pairs[*arm-'0'][1];
        audit=*check=='1';
        if(audit) replay.init(*this);
        else if(std::getenv("STRATA_ROW_REPLAY_SENTINEL"))
            throw std::runtime_error("packed PP observer disabled");
    }
"""

# Down reuse refers to the 35 six-bit layers. Direct Down on layers
# 0..4 always uses the original four-way four-bit path. Keep the same
# token bank, group padding, SwiGLU, row packing and accumulation.
PROJECT = r"""
    const int padded=g.padded[count];
    if(!dt || !s.device_signs || !panels || !y || !s.bank || !s.scratch ||
       padded<rows || padded%32 || padded>1088*8)
        throw std::runtime_error("packed PP group");
    if(s.audit) {
        q.memset(panels,255,size_t(padded/8)*sizeof(pp::Panel));
        q.memset(y,255,size_t(rows)*2048*sizeof(float));
    }
    ++s.groups;
    s.rows_seen+=rows;
    s.padded_rows+=padded;
    if(!s.gate_reuse && !s.down_reuse) {
        run.template operator()<2,2,1>();
    } else {
        pp::gather<128>(q,g,dt,s.bank,panels);
        if(s.gate_reuse) {
            ++s.gate_calls;
            if(s.gate_reuse==2) pp::product<false,false,2>(q,g,panels,y);
            else pp::product<false,false,4>(q,g,panels,y);
        } else pp::byte_product<false,false,2>(s.scratch,q,g,panels,y);
        pp::pack<true,32,4>(q,g,nullptr,dt,s.device_signs+s.layer*2560+2048,panels);
        if(s.down_reuse) {
            ++s.down_calls;
            if(s.layer<5) pp::product<true,false,4>(q,g,panels,y);
            else if(s.down_reuse==2) pp::product<true,true,2>(q,g,panels,y);
            else pp::product<true,true,4>(q,g,panels,y);
        } else if(s.layer<5) pp::byte_product<true,false,2>(s.scratch,q,g,panels,y);
        else pp::byte_product<true,true,1>(s.scratch,q,g,panels,y);
        flags();
    }
"""

REPORT = r"""
    if(s.audit) s.replay.report(s);
    std::fprintf(stderr,"ROWPACKED %d %d %d %d %d %d %d %d\n",
                 s.gate_reuse,s.down_reuse,int(s.audit),s.groups,
                 s.gate_calls,s.down_calls,s.rows_seen,s.padded_rows);
"""


def render():
    src = base.render()
    check(
        sha256(src.encode()).hexdigest()
        == "92e42e5b96e9c535753f072020651ef7be942e37156afcd5aa40d67432efe1e1",
        "PP replay base",
    )
    src = once(src, "    ProductReplay replay;", "    ProductReplay replay;\n" + FIELDS)
    src = once(src, "        replay.init(*this);", "        short_prefill_init();")
    # The arena copy list is created only once all host spans have
    # been validated in bind_cache. Check the actual route at use.
    at = "    s.layer=layer;"
    src = once(
        src, at,
        '    if(s.upload_mode!=2 || !s.direct || s.cache.size()!=40 || !s.cache[layer].host)\n'
        '        throw std::runtime_error("packed PP upload");\n' + at,
    )
    for call in ("snapshot", "before", "after"):
        at = f"    s.replay.{call}("
        src = once(src, at, f"    if(s.audit) s.replay.{call}(")
    start = src.index("    if(s.mode!=1) {")
    end = src.index("    auto plan=s.plan.data()+first;", start)
    src = once(src, src[start:end], PROJECT)
    return once(src, "    s.replay.report(s);", REPORT)


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    check((unit.BASE / pp_link.QSA.name).read_text() == unit.sources()[pp_link.QSA], "pinned attention")


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "separate packed trial")
    unit.identity(work, revision, products, FILES)
    check(
        (work / "sweep.cpp").read_text() == render()
        and (work / "late_prefill.hpp").read_text() == HEADER.read_text()
        and (work / entry.GEN.name).read_text() == generator(),
        "packed source",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        generator()
        render()
        entry.label_reader_check()
        pp_link.relink(render, "strata-row-packed-", sweep_header=HEADER.read_text, entry_render=generator)
        validate()
