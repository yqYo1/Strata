"""A bounded text PP table view on the launch thread. Decode keeps the session table."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from capture import BUILD, PREFILL, SOURCE, check, command, digest, env
from row_pp import rope_build

ROPE = SOURCE/"engine/sycl/src/kernels/cuda/native_rope.dp.cpp"
BASE = "6a75bd8c86621e49ac9eb7cf6251524a74461e8b"

VIEW = """
// This host function is never called by a kernel. The captured argument
// is the value of the selected table, not a pointer to this TLS slot.
RopeTab& prefill_rope_view() {
    static thread_local RopeTab view{};
    return view;
}

"""

SCOPE = r"""
    // Declare before Restore, which drains all participating queues first,
    // even on cancellation or a failure during the second upload.
    struct PrefillRopeStorage {
        sycl::queue* queue;
        float* ptr = nullptr;
        ~PrefillRopeStorage() {
            if (!ptr) return;
            strata::kernels::prefill_rope_view() = {};
            sycl::free(ptr, *queue);
        }
    } pp_angles{cs};
"""

STAGE = r"""
    if (std::getenv("STRATA_ROW_STAGE_ROPE") && pos0 >= 0 && n <= 65536 &&
        pos0 <= 65536 - n && !strata::kernels::mrope_table()) {
        auto& view = strata::kernels::prefill_rope_view();
        const auto tab = strata::kernels::rope_table_for(strata::kernels::rope_scaling());
        if (view.cos || !tab.cos || !tab.sin || tab.max_pos != 1048576)
            throw std::runtime_error("prefill RoPE table ownership");
        const int end = static_cast<int>(pos0 + n);
        const size_t count = size_t(end) * 32;
        pp_angles.ptr = sycl::malloc_device<float>(2 * count, *cs);
        if (!pp_angles.ptr) throw std::bad_alloc();
        cs->memcpy(pp_angles.ptr, tab.cos, count * sizeof(float)).wait_and_throw();
        cs->memcpy(pp_angles.ptr + count, tab.sin, count * sizeof(float)).wait_and_throw();
        view = {pp_angles.ptr, pp_angles.ptr + count, end};
        std::fprintf(stderr, "ROWROPE stage %d %zu\n", end, 2 * count * sizeof(float));
    }
"""


def render(route):
    check(digest(ROPE)=="d491c3c8b1ac9734c9e8de3a4d4c7c968fce3538237ef3aea59f74e22e4d302a","rope source")
    text = ROPE.read_text()
    head = "RopeTab rope_table_for(const RopeScaling& scaling) {"
    match = "    return r.tab.cos != nullptr && same_scaling(r.scaling, scaling) ? r.tab : RopeTab{};"
    check(text.count(head)==text.count(match)==1,"table dispatch")
    text = text.replace(head,VIEW+head).replace(match,"""    if (!r.tab.cos || !same_scaling(r.scaling, scaling)) return {};
    const auto& view = prefill_rope_view();
    return view.cos ? view : r.tab;""")
    pp = route.sources()[PREFILL]
    start = "    uint16_t* const carve_mixed_h = m.mixed_h;"
    end = "    } restore{*this, m, m.R, m.inj, carve_mixed_h,\n              {m.cs, m.copy, kv_prefetch ? m.kv_copy : nullptr, dpct::strata_common_async_failed}};"
    include = '#include "strata/sycl_queue.hpp"'
    check(all(pp.count(x)==1 for x in (start,end,include)),"stage anchors")
    pp = pp.replace(include,include+"""
#include "strata/kernels/mrope.hpp"
namespace strata::kernels { RopeTab& prefill_rope_view(); }
""").replace(start,SCOPE+start).replace(end,end+STAGE)
    return {rope_build.LAYER:rope_build.render(), ROPE:text, PREFILL:pp}


def guard(service, rev):
    for source, base in ((rope_build.__file__,BASE),(__file__,rev)):
        path = Path(source).resolve()
        check(service.git(service.ROOT,"show",base+":"+str(path.relative_to(service.ROOT)))==path.read_bytes(),
              path.name)


def build(service):
    rev = sys.argv[1]
    guard(service,rev)
    service.verify()
    route = service.route
    rendered = render(route)
    lines = subprocess.check_output(["/usr/bin/ninja","-t","commands","strata"],cwd=BUILD,text=True).splitlines()
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o")+1]=="strata","link")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    objects = [route.WORK/"engine_host.o", route.WORK/"engine_device.o", Path(service.BCS)/"sweep.o"]
    objects.extend(route.WORK/(p.stem+".o") for p in route.sources() if p not in rendered)
    work = Path(tempfile.mkdtemp(prefix="strata-row-rope-"))
    print(rev,work,flush=True)
    environment = env()
    hashes = {}
    for path,text in rendered.items():
        flags, = [shlex.split(s) for s in lines if s.endswith(" -c "+str(path))]
        src = work/path.name
        src.write_text(text)
        obj = src.with_suffix(".o")
        command(flags[:flags.index("-MD")]+["-iquote",path.parent,"-o",obj,"-c",src],BUILD,environment,900)
        objects.append(obj)
        hashes[obj] = digest(obj)
        print("compiled",path.name,flush=True)
    link[link.index("-o")+1] = work/"strata"
    for phase in ("link","finish"):
        guard(service,rev)
        service.verify()
        for path,text in render(route).items():
            check((work/path.name).read_text()==text,path.name)
        check(all(digest(obj)==sha for obj,sha in hashes.items()),"changed object")
        if phase=="link":
            command(link[:at]+objects+link[at:],BUILD,environment,900)
    print(json.dumps(route.manifest(work)),flush=True)
