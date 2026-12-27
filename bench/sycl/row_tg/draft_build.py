"""Compile the M=8 DFlash2 projection switch on the serial Qwen4 worker."""

import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "row_pp"))
sys.path.insert(0, str(HERE))
import pp_link
from pp_link import ROOT, BASE, BUILD, CAPACITY, check, sources, env, manifest, digest, command
import dual_unit as unit
from run import LOCK

CORE = unit.CORE / "dflash2.cpp"
HEADER = HERE / "draft_split.hpp"
LOAD = HERE / "draft_load.inc"
FILES = pp_link.FILES + tuple(
    str(p.resolve().relative_to(ROOT)) for p in [Path(__file__), Path(unit.__file__), HEADER, LOAD]
)
CORE_SHA = "2d66a37b6727952992fdb2cd996054f083f6279ddbaa4cdec5dfba9cd983d709"


def render():
    check(digest(CORE) == CORE_SHA, "G25 drafter")
    source = CORE.read_text()

    def replace(first, second):
        nonlocal source
        check(source.count(first) == 1, first)
        source = source.replace(first, second, 1)

    ns = "namespace strata::core {"
    replace(ns, LOAD.read_text() + "\n" + ns + "\nnamespace draft_test = ::row_tg::draft_projection;")
    start = "    CommonTransfer upload(*this);"
    replace(
        start,
        r"""    if ((draft_test::mode() || draft_test::audit()) && (!kQwen4Draft || kRows!=8))
        throw std::runtime_error("split requires Qwen4 block 8");
    const auto layout=draft_test::selected(tensors_,total);
    int split_count=0;
    int split_proofs=0;
    auto split_start=Clock::now();
"""
        + start,
    )
    codebook = '        if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {'
    replace(
        codebook,
        r"""        if (draft_test::mode()) {
            const auto match=std::find_if(layout.begin(),layout.end(),[&](const auto& m){
                return m.bytes && t.name==m.name;
            });
            if(match!=layout.end()){
                draft_test::load(*cs_,*match,stage.data(),tmp,blob_+t.off);
                ++split_count;
                split_proofs+=int(draft_test::audit());
                continue;
            }
        }
"""
        + codebook,
    )
    finish = "    upload.complete = true;"
    replace(
        finish,
        finish
        + r"""
    const int goal=(draft_test::mode()&1?10:0)+(draft_test::mode()&2?5:0);
    if(split_count!=goal) throw std::runtime_error("split upload count");
    std::fprintf(stderr, "ROWDRAFTLOAD %d %d %d %llu %.6f\n",draft_test::mode(),
                 split_count,split_proofs,(unsigned long long)total,ms_since(split_start));""",
    )

    begin = "        const int B = kRows;"
    replace(begin, begin + "\n        const int mask=draft_test::mode();")
    gate = "            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, xqp_, xdp_);"
    replace(
        gate,
        r"""            if(mask&1)
                draft_test::draft_split<2048>(*cs_,{blob_+find(gp).off,gate_},
                        {blob_+find(up).off,up_},6144,2,reinterpret_cast<const int8_t*>(xqp_),xdp_);
            else
    """
        + gate,
    )
    down = "            gemm({dp.c_str()}, {mlp_}, B, xqp_, xdp_);"
    replace(
        down,
        r"""            if(mask&2)
                draft_test::draft_split<6144>(*cs_,{blob_+find(dp).off,mlp_},{},
                        2048,1,reinterpret_cast<const int8_t*>(xqp_),xdp_);
            else
    """
        + down,
    )
    complete = "    return finish_capture(cs_, ok, exec_[n], err);"
    replace(
        complete,
        r"""    if (!finish_capture(cs_,ok,exec_[n],err)) return false;
    if (draft_test::audit())
        std::fprintf(stderr,"ROWDRAFTCAP %d %d\n",n,draft_test::mode());
    return true;""",
    )
    end = "    have_ctx_ = std::max<int64_t>(have_ctx_, s);"
    replace(end, "    draft_test::candidates(n_new,ndraft_,h_out_);\n" + end)
    return source


def validate():
    unit.validate(FILES)
    pp_link.inputs()
    return render()


def identity(work, rev, products):
    unit.identity(work, rev, products, FILES)
    check((work / CORE.name).read_text() == validate(), "draft translation unit")


def build():
    source = validate()
    check(CORE not in sources(), "archive-only drafter")
    lines = subprocess.check_output(
        ["/usr/bin/ninja", "-t", "commands", "strata"], cwd=BUILD, text=True, timeout=30
    ).splitlines()
    link = shlex.split(lines[-1])[2:-2]
    check(link[link.index("-o") + 1] == "strata" and link.count("libstrata_engine.a") == 2, "base link")
    link.remove("CMakeFiles/strata.dir/src/program/generate.cpp.o")
    at = link.index("libstrata_engine.a")
    (args,) = [shlex.split(line) for line in lines if line.endswith(" -c " + str(CORE))]
    flags = args[: args.index("-MD")] + ["-iquote", CORE.parent, "-iquote", HERE]
    environment = env()
    work = Path(tempfile.mkdtemp(prefix="strata-row-dgx-"))
    print(sys.argv[1], work, flush=True)
    link[link.index("-o") + 1] = work / "strata"
    path = work / CORE.name
    obj = work / "dflash2.o"
    path.write_text(source)

    def guard():
        check(path.read_text() == source == validate(), "draft drift")

    guard()
    print(command(flags + ["-o", obj, "-c", path], BUILD, environment, 900), flush=True)
    sha = digest(obj)
    gen = CAPACITY / "generate.o"
    objects = [obj, BASE / "engine_host.o", BASE / "engine_device.o", BASE / "sweep.o"]
    objects.extend(gen if p == pp_link.public.build.GEN else BASE / (p.stem + ".o") for p in sources())
    check(objects.count(gen) == 1 and len(objects) == len(set(objects)), "draft link")
    guard()
    check(digest(obj) == sha, "object before link")
    print(command(link[:at] + objects + link[at:], BUILD, environment, 900), flush=True)
    guard()
    check(digest(obj) == sha, "object after link")
    print(json.dumps(manifest(work)), flush=True)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
