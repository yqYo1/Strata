"""Short PP control with checked INT8 and NVFP4 streaming state diagnostics."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import front_build as base
from front_build import LOCK, ROOT, check, edit, pp_link, shift, unit

FILES = base.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)


def entry():
    # layer.cpp allocates four aligned host planes, ordered K, V, Ks, Vs.
    # Check their actual order, sizes and extent independently of kv_arrays.
    # Keep both the whole-page SYCL copy and the per-head CPU reference.
    src = edit(base.entry(),
               "if (st.kv_mode != 1 || !st.kv_nvfp4 || qs.page_size != 4 ||",
               """if (st.kv_mode != 1 || st.kv_nvfp4 == st.kv_int8 ||
                        st.kv_hybrid || st.kv_q4 || qs.page_size != 4 ||""")
    src = edit(src, """                    for (const auto& [pool, w] : kv_arrays(st)) {
                        // The host and device base addresses need not be equal.""",
               """                    const auto planes = kv_arrays(st);
                    const auto& host = st.host;
                    if (planes.size() != 4 || planes[0].first != host.k_q || planes[1].first != host.v_q ||
                        planes[2].first != host.k_scale || planes[3].first != host.v_scale ||
                        st.max_cells != 1048576 || st.n_pages != 262144)
                        throw std::runtime_error("unexpected diagnostic KV planes");
                    uintptr_t next = reinterpret_cast<uintptr_t>(st.host_device_base);
                    for (size_t plane = 0; plane < planes.size(); ++plane) {
                        const auto& [pool, w] = planes[plane];
                        const int64_t row_bytes = st.kv_int8 ? (plane < 2 ? 256 : 8) : (plane < 2 ? 128 : 16);
                        // The host and device base addresses need not be equal.""")
    return edit(src, """                            (w != 128 && w != 16) ||
                            size_t(end_cell) * 2 * w > st.host_allocation_bytes - (addr - base))
                            throw std::runtime_error("serial PP diagnostic pool bounds");""",
                """                            w != row_bytes || addr != next ||
                            size_t(st.n_pages) * 8 * w > st.host_allocation_bytes - (addr - base))
                            throw std::runtime_error("serial PP diagnostic pool bounds");
                        next = addr + size_t(st.n_pages) * 8 * w;""")


def units():
    prev = base.units()
    check(len(prev) == 6 and prev[2][1] is base.entry, "serial generator replacement")
    return (*prev[:2], (prev[2][0], entry), *prev[3:])


def validate():
    unit.validate(FILES)
    base.validate()
    entry()


def identity(work, revision, products, *, full):
    for path in FILES:
        check((ROOT / path).read_bytes() == unit.git(ROOT, "show", sys.argv[1] + ":" + path), path)
    check(work != pp_link.CAPACITY and len(products) == 13 and set(products) ==
          {"strata"} | {p.name for p, _ in units()} | {p.with_suffix(".o").name for p, _ in units()},
          "short KV products")
    unit.identity(work, revision, products, FILES)
    if full:
        validate()
        for p, emit in units():
            check((work / p.name).read_text() == emit(), p.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        base.prefill()
        base.suffix.label_reader_check()
        pp_link.relink(shift.render, "strata-row-frontkv-", prefill_view=base.prefill,
                       entry_render=entry, decode_units=units()[3:])
        validate()
