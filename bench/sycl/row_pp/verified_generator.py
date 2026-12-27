"""Get the validated public generator once, just for this render."""

from hashlib import sha256
from pathlib import Path
import sys
import pp_link
from pp_link import CAPACITY, ROOT, check, public
from run import git


def origins():
    """Bind verifier imports to this checkout independently of run.git."""
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    if root != ROOT or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError("controller root or interpreter")
    import subprocess

    def read_git(*args):
        return subprocess.check_output(["/usr/bin/git", *args], cwd=root, timeout=30)

    rev = read_git("rev-parse", "HEAD").decode().strip()
    if sys.argv[1:] != [rev] or read_git("rev-parse", "@{u}").decode().strip() != rev:
        raise RuntimeError("unpublished controller")
    locations = {
        "run": "row_int/run.py",
        "engine": "row_int/engine.py",
        "capture": "row_int/capture.py",
        "build_dual": "lut_probe/build_dual.py",
        "live_mixed": "lut_probe/live_mixed.py",
        "verified_generator": "row_pp/verified_generator.py",
        "dual_unit": "row_pp/dual_unit.py",
        "dual_http": "row_pp/dual_http.py",
        "capacity_build": "row_pp/capacity_build.py",
        "pp_link": "row_pp/pp_link.py",
    }
    for name, rel in locations.items():
        path = here.parent / rel
        mod = sys.modules[name]
        if Path(mod.__file__).resolve() != path or path.is_symlink():
            raise RuntimeError(("verifier module", name))
    if (
        git is not sys.modules["run"].git
        or Path(git.__code__.co_filename).resolve() != here.parent / locations["run"]
    ):
        raise RuntimeError("verifier import")
    loaded = set()
    for module in tuple(sys.modules.values()):
        loc = getattr(module, "__file__", None)
        if not loc:
            continue
        path = Path(loc)
        if path.is_absolute() and path.is_relative_to(root):
            if path.resolve() != path:
                raise RuntimeError(("source alias", loc))
            loaded.add(path)
    if sys.argv[0] in ("", "-", "-c") or Path(sys.argv[0]).resolve() not in loaded:
        raise RuntimeError("entry module")
    for path in sorted(loaded):
        if path.read_bytes() != read_git("show", rev + ":" + str(path.relative_to(root))):
            raise RuntimeError(("module differs", path))


def read(paths):
    # This path re-renders capacity_build and checks both the capacity
    # manifest and the original dual sources and link objects. Keep the
    # resulting bytes local to this call. No cached guard across launches.
    origins()
    pp_link.inputs()
    check(
        set(pp_link.FILES).issubset(paths) and str(Path(__file__).resolve().relative_to(ROOT)) in paths,
        "recipe coverage",
    )
    for path in dict.fromkeys(paths):
        check((ROOT / path).read_bytes() == git(ROOT, "show", sys.argv[1] + ":" + path), path)
    name = public.build.GEN.name
    image = (CAPACITY / name).read_bytes()
    check([len(image), sha256(image).hexdigest()] == public.PRODUCTS[name], "public generator changed")
    return image.decode("utf-8")


def verify_page_spans():
    # Compare the historical cell order to the batched prefix plus
    # unchanged page tail. Units are contiguous physical cell indices.
    from itertools import chain

    def historical(start, end):
        for pg in range(start // 4, (end + 3) // 4):
            for head in range(2):
                for offset in range(max(0, start - 4 * pg), min(4, end - 4 * pg)):
                    yield (2 * pg + head) * 4 + offset

    for length in (*range(18), 2051, 2052, 32896, 36861):
        end = length - length % 4
        expected = list(historical(0, length))
        candidate = list(chain(range(2 * end), historical(end, length)))
        check(expected == candidate, "cell grouping")
        for w in (16, 128):
            n = 2 * w * end
            check(
                n % (8 * w) == 0 and sum(min(65536, n - i) for i in range(0, n, 65536)) == n, "byte chunks"
            )


def contiguous_state(source):
    # The serial 1M smoke configuration uses host-backed QSA pages.
    # Reuse this fork's FILL diagnostic batching in a normal GEN as
    # well. Hash exactly the same bytes. No change to reads beginning
    # inside a page, nor to the check that uploads are finished.
    verify_page_spans()
    start = "#if defined(STRATA_Q4_CONTEXT_GATE)\n                    // Whole pages cover the same contiguous byte sequence"
    check(source.count(start) == 1, "page batching guard")
    body = source[source.index(start) :]
    span, end, rest = body.partition("#endif\n")
    check(
        end
        and span.count("#") == 1
        and "if (c0 == 0 && c1 >= ps)" in span
        and "size_t(c0) * qs.n_head_kv * per_cell" in span,
        "contiguous page range",
    )
    before = """                    for (const auto& [pool, w] : kv_arrays(st)) {
                        h_kv = hash_cells(pool, w, 0, L, h_kv);
                        h_stale = hash_cells(pool, w, L, end_cell, h_stale);
                    }"""
    checked = """                    if (st.kv_mode != 1 || !st.kv_nvfp4 || qs.page_size != 4 ||
                        qs.head_dim != 256 || qs.n_head_kv != 2 || L < 0 || L > end_cell ||
                        end_cell % 4 != 0 || end_cell > st.max_cells || !st.host_cpu_base || !st.host_device_base)
                        throw std::runtime_error("unexpected serial PP diagnostic layout");
                    for (const auto& [pool, w] : kv_arrays(st)) {
                        // The host and device base addresses need not be equal.
                        const auto base = reinterpret_cast<uintptr_t>(st.host_device_base);
                        const auto addr = reinterpret_cast<uintptr_t>(pool);
                        if (addr < base || addr - base > st.host_allocation_bytes ||
                            (w != 128 && w != 16) ||
                            size_t(end_cell) * 2 * w > st.host_allocation_bytes - (addr - base))
                            throw std::runtime_error("serial PP diagnostic pool bounds");
                        const auto* cpu = st.host_cpu_base + (addr - base);
                        auto by_head = [&](int64_t start, int64_t end, uint64_t hash) {
                            for (int64_t pg = start / 4; 4 * pg < end; ++pg) {
                                for (int head = 0; head < 2; ++head) {
                                    const int64_t lo = std::max<int64_t>(start, 4*pg);
                                    const int64_t hi = std::min<int64_t>(end, 4*pg+4);
                                    const auto off = (pg*8 + head*4 + (lo%4))*w;
                                    hash = fnv1a(cpu + off, size_t((hi-lo)*w), hash);
                                }
                            }
                            return hash;
                        };
                        const auto prior = by_head(0, L, h_kv);
                        const auto suffix = by_head(L, end_cell, h_stale);
                        h_kv = hash_cells(pool, w, 0, L, h_kv);
                        h_stale = hash_cells(pool, w, L, end_cell, h_stale);
                        hash_ok = hash_ok && h_kv == prior && h_stale == suffix;
                    }"""
    check(rest.count(before) == 1 and rest.count("if (!hash_ok) {") >= 1, "checked fingerprint loop")
    rest = rest.replace(before, checked)
    return source[: source.index(start)] + span.split("\n", 1)[1] + rest
