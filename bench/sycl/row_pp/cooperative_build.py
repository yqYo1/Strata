"""Wire the measured XMX QSA steps into the existing identity-mapped PP scratch."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bytes_build as linear
import empty_compare
from bytes_build import LOCK, PREFILL, ROOT, check, once, pp_link, unit
from page_compare import LANES

COVERAGE = HERE / "pv_shape.inc"
FILES = tuple(dict.fromkeys(
    (*linear.FILES, *empty_compare.FILES, *(str(p.relative_to(ROOT)) for p in (Path(__file__).resolve(), COVERAGE)))
))
# Diagnostic choices in increasing dependency order. Values are the
# specializations from the component comparisons, never decode settings.
VARIANTS = (1, 101, 357, 869, 1893, 5989, 14181)


def render():
    source = empty_compare.render()
    check(
        sha256(source.encode()).hexdigest()
        == "23f7413cf3206fba5636d029dbbe9bb4c68185bc18d56117a3488cdf99446f9b",
        "verified PP kernels",
    )
    # The component binary also contains the losing partial-max-only,
    # transposed-K and row-sharing controls. Do not select those here.
    return source


def caller():
    src = linear.caller()
    check(
        sha256(src.encode()).hexdigest()
        == "0d584700ac7aa2398f42eb25424ba0220ba330bf91f92dff53aba6cd7d4b0187",
        "baseline scratch owner",
    )

    def edit(a, b):
        nonlocal src
        src = once(src, a, b)

    levels = ", ".join(map(str, VARIANTS))
    edit(
        """    // One bit per conversion, then the independent probability orientation.
    return 1u + 32u * (mask & 3u) + ((mask & 4u) ? 4u : 0u);""",
        f"""    constexpr unsigned modes[] = {{{levels}}};
    if (mask >= sizeof(modes) / sizeof(*modes))
        throw std::runtime_error("invalid PP step");
    return modes[mask];""",
    )
    edit("struct Prefix {", LANES.read_text() + "\nstruct Prefix {")
    # Context capacity alone cannot establish the allocation span.
    # Alloc::take includes a full guard even on an aligned payload.
    # Check the guard in both distances. Keep it outside Prefix::view.
    check("((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull" in src, "arena padding")
    edit(
        "    static constexpr size_t capacity = 262144;",
        """    static constexpr size_t capacity = 262144;
    static constexpr size_t pitch = capacity * per_page + 256;
    static_assert(pitch == 268435712);""",
    )
    edit("row_trial && staged && !kv_prefetch && pools.page_table==m.ident_table &&",
         "row_trial && staged && !kv_prefetch && !stage_own() && pools.page_table==m.ident_table &&")
    edit(
        "pages == int64_t(Prefix::capacity) && total == pages && s.n_head == 16 &&",
        """pages == int64_t(Prefix::capacity) && total == pages && s.n_head == 16 &&
                   reinterpret_cast<uintptr_t>(v) == reinterpret_cast<uintptr_t>(k) +
                       Prefix::pitch &&
                   reinterpret_cast<uintptr_t>(pools.k_scale) == reinterpret_cast<uintptr_t>(v) +
                       Prefix::pitch && cap == 2051 &&""",
    )
    view = "    const int8_t *view(sycl::queue &q, int8_t *p) const {"
    edit(view, "    template<unsigned Layout>\n" + view)
    edit(
        "output[2 * i + part] = int8_t((code & (8 << (4 * part))) ? -mag : mag);",
        "emit_lane<Layout>(output, i, part, int8_t((code & (8 << (4 * part))) ? -mag : mag));",
    )
    edit(
        """        if (mask & 1u)
            pools.k_q = view(q, key);
        if (mask & 2u)
            pools.v_q = view(q, value);""",
        """        if (mask) {
            pools.k_q = view<0>(q, key);
            pools.v_q = mask == 1 ? view<0>(q, value) : view<2>(q, value);
        }""",
    )
    edit(
        """choice(option("STRATA_ROW_PP_E2M1", '7')),
          audit(option("STRATA_ROW_PP_E2M1_CHECK", '1') != 0) {
        if (audit && choice != 7)""",
        """choice(option("STRATA_ROW_PP_STEPS", '6')),
          audit(option("STRATA_ROW_PP_STEPS_CHECK", '1') != 0) {
        if (std::getenv("STRATA_ROW_PP_E2M1") || std::getenv("STRATA_ROW_PP_E2M1_CHECK"))
            throw std::runtime_error("conflicting PP comparison");
        if (audit && choice != 6)""",
    )
    edit('if (choice || audit || std::getenv("STRATA_ROW_PP_E2M1"))',
         'if (choice || audit || std::getenv("STRATA_ROW_PP_STEPS"))')
    edit("for (unsigned i = 1; i < 7; ++i)", "for (unsigned i = 1; i < choice; ++i)")
    insert = "    void reserve() {"
    edit(insert, COVERAGE.read_text() + "\n" + insert)
    # Poison only the scratch output region, including rounded last-page
    # rows. Otherwise an omitted store can inherit the preceding variant's
    # correctly expanded value and pass the comparison.
    edit(
        "        if (audit) {\n            reserve();",
        """        auto poison = [&] {
            const size_t bytes = 2 * prefix.occupied * Prefix::per_page;
            q.memset(prefix.key + Prefix::offset, 0x7f, bytes);
            q.memset(prefix.value + Prefix::offset, 0x80, bytes);
        };
        if (audit) {
            reserve();
            coverage(steps, ids, cap, pools.page_table, layer, pos, n);""",
    )
    edit("                auto local = prefix.prepare(q, pools, m);",
         "                if (m) poison();\n                auto local = prefix.prepare(q, pools, m);")
    edit("        auto local = prefix.prepare(q, pools, mask);",
         "        if (audit) poison();\n        auto local = prefix.prepare(q, pools, mask);")
    return src


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "separate PP worker")
    unit.identity(work, revision, products, FILES)
    check(
        (work / pp_link.QSA.name).read_text() == render() and (work / PREFILL.name).read_text() == caller(),
        "PP device and host inputs",
    )


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        pp_link.relink(render, "strata-row-steps-", prefill_view=caller)
        validate()
