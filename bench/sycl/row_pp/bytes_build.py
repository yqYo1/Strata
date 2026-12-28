"""A private in-order Qwen4 layer-major dispatch. No decode or persistent format change."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_link
import dual_unit as unit
import value_unit
import value_expand
import edge_unit
from dual_unit import LOCK, ROOT, check
from engine import PREFILL

LOCALS = HERE / "stage_bytes.inc"
HEADER = PREFILL.parent / "qwen4_qsa_trial.hpp"
FILES = pp_link.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (__file__, unit.__file__, pp_link.__file__, value_unit.__file__, value_expand.__file__, LOCALS,
              edge_unit.__file__, edge_unit.EDGE)
)


def once(src, old, new):
    check(src.count(old) == 1, old)
    return src.replace(old, new)


def render():
    source = value_expand.render()
    check(
        sha256(source.encode()).hexdigest()
        == "55985c60b905898d2d4670e7a5c6c66b97c1dc6e73970a6d0fe32c696914e9dd",
        "expanded PV reference",
    )
    # Add the three K/V combinations without the probability transpose.
    source = once(
        source,
        "const unsigned expanded = qwen4_prefill==101",
        """const unsigned before = qwen4_prefill;
    const unsigned expanded = qwen4_prefill==101""",
    )
    source = once(
        source,
        "if (value_rows) qwen4_prefill = 1;",
        "if (value_rows || before==33 || before==65 || before==97) qwen4_prefill = 1;",
    )
    source = once(
        source,
        "if (expanded==3) launch<2, 2, true, 101>",
        """if (before==33) launch<2, 2, true, 33>(*st, b, nb);
        else if (before==65) launch<2, 2, true, 65>(*st, b, nb);
        else if (before==97) launch<2, 2, true, 97>(*st, b, nb);
        else if (expanded==3) launch<2, 2, true, 101>""",
    )
    source = once(
        source, "(Variant&31u)==5 && Variant<=101", "((Variant&31u)==5 || (Variant&31u)==1) && Variant<=101"
    )
    return once(
        source,
        "static_assert(ValueRows && NVFP4 && G==8 && PL==2);",
        "static_assert(NVFP4 && G==8 && PL==2);",
    )


def caller():
    # Only this translation unit includes QsaTrial. The changed class has
    # a private name so no other definition can resolve to its methods.
    src = (unit.BASE / PREFILL.name).read_text()
    check(
        sha256(src.encode()).hexdigest()
        == "23387609f0a694151fc602861fb4c53c10decafeba12410015063ec126be4a1f",
        "PP caller",
    )
    header = HEADER.read_text()
    check(
        sha256(header.encode()).hexdigest()
        == "cd551132ee16cf13fd0ca2c9a684e326b9f31eedf694e0582d35cf45ed8962f3",
        "QsaTrial",
    )
    header = once(header, "#pragma once\n", "")
    header = once(
        header,
        "I cap, const Shapes& s, float* output, I rows) {",
        "I cap, const Shapes& s, float* output, I rows, unsigned layout=0) {",
    )
    header = once(header, "submit(attention());", "submit(layout ? layout : attention());")
    src = once(src, '#include "qwen4_qsa_trial.hpp"', header + "\n" + LOCALS.read_text() + "\n" + edge_unit.EDGE.read_text())
    start = "    qwen4::QsaTrial qsa_trial(*m.cs, s, m.cap, m.max_blocks, m.sel_batch, T_c, bool(probe));"
    src = once(src, start, start + "\n    strata::prefill::row_bytes::Pass row_bytes_pass(*m.cs);")
    src = once(
        src,
        "qsa_trial.attend(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T);",
        """row_bytes_pass.attend(qsa_trial, m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn,
                                p0, T, l, row_trial && staged && !kv_prefetch && pools.page_table==m.ident_table &&
                                ss.qsa_states[ss.qsa_primary()].kv_nvfp4 && ss.qsa_states[ss.qsa_primary()].kv_mode==1,
                                st.n_pages, ss.qsa_states[ss.qsa_primary()].n_pages,
                                m.stage.k_q, m.stage.v_q);""",
    )
    return edge_unit.inject(src.replace("QsaTrial", "QsaByteTrial"), once)


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "independent worker")
    unit.identity(work, revision, products, FILES)
    check(
        (work / pp_link.QSA.name).read_text() == render() and (work / PREFILL.name).read_text() == caller(),
        "worker inputs",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        pp_link.relink(render, "strata-row-pp-edge-", prefill_view=caller)
        validate()
