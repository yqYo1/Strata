"""Expose only the PP GDN2 branch of the checked G25 prefill source."""

from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_int"))
from capture import SOURCE
from run import check

FILE = SOURCE / "engine/sycl/src/prefill/kernels.dp.cpp"
INPUT = "e13337301637b2fe66ae808943dd1cb9a15f253188af5d5d77513d70916f06ec"
STEP = HERE / "prefill_lag.inc"


def render():
    raw = FILE.read_bytes()
    check(sha256(raw).hexdigest() == INPUT, "G25 prefill kernels")
    source = raw.decode()
    head = "template<bool Pair>\ninline void gdn_prefill_register_qk("
    stop = "    auto update = [&](int64_t t, const Inputs& input) {"
    begin = "template<bool Pair> class Qwen4PrefillRegister;"
    finish = "\nvoid gdn_recurrence_variant(int variant,"
    before = "            qwen4_prefill_register_launch<true>(stream, state, h, gate, beta, y, T);"
    for anchor in (head, stop, begin, finish, before):
        check(source.count(anchor) == 1, anchor)

    # The pinned Niko/fork Qwen4 loader and original launch geometry.
    # Each specialization has a different type. No header or class
    # layout changes, and no replacement of the existing control.
    entry = source[source.index(head) : source.index(stop)]
    entry = entry.replace("template<bool Pair>", "template<int Policy>").replace(
        "gdn_prefill_register_qk", "qwen4_prefill_lag_step"
    )
    entry += STEP.read_text()
    source = source.replace(head, entry + "\n" + head)
    call = source[source.index(begin) : source.index(finish)]
    for a, b, n in [
        ("template<bool Pair>", "template<int Policy>", 2),
        ("Qwen4PrefillRegister", "Qwen4PrefillLag", 2),
        ("qwen4_prefill_register_launch", "qwen4_prefill_lag_launch", 1),
        ("partial(2 * RG * CB, cgh)", "partial(4 * RG * CB, cgh)", 1),
        ("<Pair>", "<Policy>", 2),
        ("gdn_prefill_register_qk", "qwen4_prefill_lag_step", 1),
        ("Pair ? Receipt::gdn_paired : Receipt::gdn_reg", "Receipt::gdn_paired", 1),
    ]:
        check(call.count(a) == n, a)
        call = call.replace(a, b)
    check("Pair" not in call and "reqd_sub_group_size(16)" in call, "alternate launch")
    call += """
// The component calls this on its submitting thread before each unit.
// The model trial selects only once at process initialization.
static thread_local int qwen4_prefill_lag_mode = 0;
static thread_local unsigned qwen4_prefill_lag_visits = 0;
unsigned qwen4_prefill_lag_select(int mode) {
    if (mode < 0 || mode > 3)
        throw std::invalid_argument("invalid prefill recurrence selector");
    const auto previous = qwen4_prefill_lag_visits;
    qwen4_prefill_lag_mode = mode;
    qwen4_prefill_lag_visits = 0;
    return previous;
}
"""
    source = source.replace(finish, "\n" + call + finish)
    body = "            ++qwen4_prefill_lag_visits;\n            switch (qwen4_prefill_lag_mode) {\n"
    body += "                case 0: " + before.strip() + " break;\n"
    for mode in (1, 2, 3):
        body += f"                case {mode}: qwen4_prefill_lag_launch<{mode}>(stream, state, h, gate, beta, y, T); break;\n"
    body += '                default: throw std::runtime_error("PP recurrence selection");\n            }'
    return source.replace(before, body)
