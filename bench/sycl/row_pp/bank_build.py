"""Isolate Qwen4 PP byte-plane addresses on one in-order compute queue."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_unit as unit
import pp_link
import verified_generator
from bytes_build import once
from dual_unit import LOCK, ROOT, check
from engine import PREFILL

HEADER = HERE / "prefill_banks.inc"
FILES = tuple(dict.fromkeys((*pp_link.FILES, *(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (__file__, HEADER, unit.__file__, verified_generator.__file__,
              HERE / "bridge.inc", HERE / "spans.hpp", HERE / "bytes_build.py")
))))


def frozen(path, digest):
    src = path.read_text()
    check(sha256(src.encode()).hexdigest() == digest, str(path))
    return src


def entry():
    src = frozen(pp_link.CAPACITY / "generate.cpp",
                 "ea6daa83d5ace1a08407fe1158cf777ca94d1aeae24277d951d31303bfddd11e")
    return verified_generator.contiguous_state(src)


def caller():
    src = frozen(unit.BASE / "prefill.cpp",
                 "23387609f0a694151fc602861fb4c53c10decafeba12410015063ec126be4a1f")
    include = '#include "' + str(HERE.parent / "row_int/sweep.hpp") + '"'
    src = once(src, include, include + """
namespace row_prefill_trial {
std::shared_ptr<Sweep> open_prefill_banks(sycl::queue&, const Resident&, int64_t, int64_t,
                                         int64_t, int64_t, int64_t, void*, void*);
}""")
    # Check the actual Alloc schedule before exposing any pointers. No
    # duplicate ownership, no persistent pointers alongside m.row_loan.
    bind = """    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve_lm((size_t) T_c, (size_t) W, &o)) {"""
    src = once(src, bind, """    m.lm.active = false;
    m.row_loan = nullptr;
    static_assert(GEMM_SCRATCH * sizeof(uint16_t) == (64u << 20));
    static_assert(GEMM_WS == (32u << 20));
    if (ok && (gs != borrow || (uint8_t*)ws != (uint8_t*)borrow + (64u << 20) + 256 ||
               borrow_bytes < (96u << 20) + 512))
        throw std::runtime_error("PP arena prefix");
""" + bind)
    src = once(src, "        auto row_trial = row_prefill_trial::open(*cs, m.row_resident, W_mw, L, N, K, NEr);",
               """        if (!m.lm.active || !m.borrowed || !m.row_loan || copy_events || kv_prefetch ||
            cs != m.cs || !cs->is_in_order() || projections || W_cap > 16384 || T_c != 2048)
            throw std::runtime_error("PP product queue or loan");
        auto row_trial = row_prefill_trial::open_prefill_banks(
            *cs, m.row_resident, W_mw, L, N, K, NEr, m.row_loan,
            (uint8_t*)m.row_loan + GEMM_SCRATCH * sizeof(uint16_t) + 256);""")
    return src


def render():
    src = frozen(unit.BASE / "sweep.cpp",
                 "1333c50c16891935c8e4562ce90c654d5f9737143c724eb8a63cf387e9ed1d82")
    src = once(src, "struct Sweep {", '#include "late_prefill.hpp"\nstruct Sweep {\n    PrefillBanks banks;')
    src = once(src, "owned.reserve(9);", "owned.reserve(12);")
    src = once(src, "std::shared_ptr<Sweep> open(sycl::queue& q,const Resident& resident,"
                    "int64_t rows,int64_t layers,int64_t width,int64_t k,int64_t experts) {",
               """std::shared_ptr<Sweep> open_prefill_banks(sycl::queue& q,const Resident& resident,
        int64_t rows,int64_t layers,int64_t width,int64_t k,int64_t experts,void* gs,void* ws) {""")
    src = once(src, "    if(*route=='0') return {};",
               """    if(*route!='5' || rows>16384) throw std::runtime_error("PP sweep required");""")
    src = once(src, "    state->init(root);", "    state->banks.bind(q,gs,ws);\n    state->init(root);")
    src = once(src, "        bad=allocate<int>(1);", "")
    src = once(src, "        q.memset(bad,0,4);", "        q.memset(bad,0,planes==8 ? 8 : 4);")
    src = once(src, """    int bad=0;
    s.q.memcpy(&bad,s.bad,4).wait_and_throw();""",
               """    int flags[2]={};
    s.q.memcpy(flags,s.bad,s.planes==8 ? 8 : 4).wait_and_throw();
    int bad=flags[0];
    if(flags[1]) throw std::runtime_error("PP product audit "+std::to_string(flags[1]));""")
    src = once(src, "        scratch=allocate<uint32_t>(pp::byte_scratch_words);", "")
    where = "        if(mode==3 || planes==8) reference=allocate<float>(8192*2048);"
    src = once(src, where, """        if(format.mixed || mode!=5 || (planes!=7 && planes!=8))
            throw std::runtime_error("PP banks require tagged planes");
        bad=allocate<int>(planes==8 ? 2 : 1);
        if(!banks.gate) banks.gate=allocate<uint32_t>(pp::byte_scratch_words+(planes==8 ? 64 : 0));
        if(!banks.down) banks.down=banks.gate;
        scratch=banks.gate;
""" + where)
    src = once(src, "    s.offset+=rows;", "    if(s.format.compact(s.layer)) throw std::runtime_error(\"PP compact layer\");\n    s.banks.record(s.layer,count);\n    s.offset+=rows;")
    where = "        else pp::grouped_bytes<gate,down,wide>"
    src = once(src, where, """        else if(s.banks.choice || s.planes==8)
            s.banks.product<gate,down,wide>(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,s.planes==8?bad+1:nullptr);
""" + where)
    src = once(src, '    std::fprintf(stderr,"ROWPLANES ', '    s.banks.report(s.n);\n    std::fprintf(stderr,"ROWPLANES ')
    return src


def validate():
    # inputs -> public.verify -> capacity_build.identity -> render ->
    # unit.validate already checks the full dual worker at this boundary.
    pp_link.inputs()
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    frozen(ROOT / "include/strata/sycl/qwen4_row_prefill.hpp",
           "41ad1fc93e898a748b38de8eb742a6ea89a9bcb427ef73a870648cd04276b86a")


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "independent PP worker")
    unit.identity(work, revision, products, FILES)
    for name, expected in (("generate.cpp", entry()), (PREFILL.name, caller()),
                           ("sweep.cpp", render()), ("late_prefill.hpp", HEADER.read_text())):
        check((work / name).read_text() == expected, name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        pp_link.relink(render, "strata-row-banks-", sweep_header=HEADER.read_text,
                       prefill_view=caller, entry_render=entry)
        validate()
