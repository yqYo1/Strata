"""Compare four-row PP pages against linear E2M1 expansion, including preparation."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import page_unit
import value_compare
from dual_unit import LOCK, ROOT, check

LANES = HERE / "page_layout.inc"
FILES = value_compare.FILES + tuple(
    str(Path(p).resolve().relative_to(ROOT))
    for p in (__file__, page_unit.__file__, LANES)
)


def replace(text, old, new, count=1):
    check(text.count(old) == count, old)
    return text.replace(old, new)


def fixture():
    src = value_compare.fixture()

    def edit(old, new, count=1):
        nonlocal src
        src = replace(src, old, new, count)

    edit(
        "        const auto t0 = std::chrono::steady_clock::now();",
        """        if (turn < 0) {
            q.memset(wk.data.ptr, 77, 2*wk.bytes).wait_and_throw();
            q.memset(wv.data.ptr, 77, 2*wv.bytes).wait_and_throw();
        }
        const auto t0 = std::chrono::steady_clock::now();""",
    )
    edit("struct Wide {", LANES.read_text() + "\nstruct Wide {")
    edit(
        "const int8_t *use(bool change) const {\n        if (!change)\n            return packed;",
        """const int8_t *use(unsigned layout) const {
        need(layout <= 2 && bytes%512==0,"whole pages");
        if (layout==1) return convert<1>();
        if (layout==2) return convert<2>();
        return convert<0>();
    }
    template<unsigned layout>
    const int8_t *convert() const {""",
    )
    edit(
        "output[2 * i + part] = int8_t((code & (8 << (4 * part))) ? -mag : mag);",
        "emit_lane<layout>(output,i,part,int8_t((code & (8 << (4 * part))) ? -mag : mag));",
    )
    edit(
        "void proof(const std::vector<int8_t> &src)",
        "void proof(const std::vector<int8_t> &src, unsigned layout)",
    )
    edit(
        'need(out[2 * i] == ref[code & 15] && out[2 * i + 1] == ref[code >> 4], "expanded byte");',
        """for (unsigned h=0;h<2;++h) {
                const size_t row=i/128, d=(i%128)*2+h;
                size_t j=row*256+d;
                if(layout==1)j=((row/4*8+d/32)*4+row%4)*32+d%32;
                if(layout==2)j=(row/4*256+d)*4+row%4;
                need(out[j]==ref[(code>>(4*h))&15],"physical lane");
            }""",
    )
    for old, new in (
        ("wk.use(orient & 32u)", "wk.use((orient>>7)&1)"),
        ("wv.use(orient & 64u)", "wv.use((orient>>7)&2)"),
        ("if(orient&32u) wk.proof(k);", "wk.proof(k,(orient>>7)&1);"),
        ("if(orient&64u) wv.proof(v);", "wv.proof(v,(orient>>7)&2);"),
        ("5u, 37u, 69u, 101u", "101u, 229u, 357u, 485u"),
        ("5 + 32 * arm", "101 + 128 * arm"),
        ("if (arm & 1)\n                wk.proof(k);", "wk.proof(k,arm&1);"),
        ("if (arm & 2)\n                wv.proof(v);", "wv.proof(v,arm&2);"),
    ):
        edit(old, new)
    return src


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        value_compare.compare(FILES, page_unit.render, fixture)
