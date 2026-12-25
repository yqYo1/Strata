"""Pair output strips in private PP kernels. Keep the original kernels as controls."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import bcs_build as bcs
from row_service import ROOT, check, git


HEADER = ROOT/"include/strata/sycl/qwen4_row_prefill.hpp"
PAIR = Path(__file__).with_name("paired.inc")


def render():
    # Only instantiate the new product for the packed planes. Preserve the
    # expansion, packing and epilogue contracts of the pinned row-v1 header.
    src = HEADER.read_text()
    start = src.index("template<bool down,bool six,int format=0>")
    kernel = src.index("    constexpr int reuse=4;", start)
    product = src[start:kernel].replace("void byte_product(", "void paired_product(")
    wrapper = src[src.index("template<int gate=0,int down=0,int wide=0>", kernel):
                  src.index("// Build disjoint forward chains", kernel)]
    wrapper = wrapper.replace("void grouped_bytes(", "void tiled_bytes(int mask,")
    for args,bit in (("false,false,gate",1),("true,false,down",2),("true,true,wide",2)):
        name = "byte_product<"+args+">"
        check(wrapper.count(name)==1, name)
        wrapper = wrapper.replace(name, "((mask&"+str(bit)+")?paired_product<"+args+">:"+name+")")
    text = bcs.render()

    def replace(old, new):
        nonlocal text
        check(text.count(old)==1, old)
        text = text.replace(old, new)

    scope = "namespace row_prefill_trial {"
    replace(scope, "namespace strata::sycl_backend::qwen4_row::prefill {\n"+
            product+PAIR.read_text()+wrapper+"}\n"+scope)
    replace("    int planes=0;", "    int planes=0, tile=0;\n    long long padded=0;")
    before = "        if(mode==3 || planes==8)"
    replace(before, """
        const char* value=std::getenv("STRATA_ROW_PP_TILE");
        if(!value || *value<'0' || *value>'3' || value[1] || mode!=5 ||
           (planes!=7 && planes!=8)) throw std::runtime_error("PP tile setting");
        tile=*value-'0';
"""+before)
    replace("    s.offset+=rows;", "    s.padded+=g.padded[count];\n    s.offset+=rows;")
    call = "pp::grouped_bytes<gate,down,wide>(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,"
    replace(call, """if constexpr(gate==2)
            pp::tiled_bytes<gate,down,wide>(s.tile,q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                                            s.scratch,pp::byte_scratch_words);
        else """+call)
    replace("    int bad=0;", r'''    std::fprintf(stderr,"ROWTILE %d %d %lld\n",s.tile,s.planes,s.padded);
    int bad=0;''')
    return text


def inputs():
    bcs.inputs()
    path = Path(__file__).resolve()
    check(git(ROOT, "show", sys.argv[1]+":"+str(path.relative_to(ROOT)))==path.read_bytes(), path)
    for item in (HEADER,PAIR):
        check(git(ROOT, "show", sys.argv[1]+":"+str(item.relative_to(ROOT)))==item.read_bytes(),item)
    old = bcs.bridge.service.BCS_REV
    check(git(ROOT, "show", old+":bench/sycl/row_pp/bcs_build.py")
          ==Path(bcs.__file__).read_bytes(), "original BCS recipe")


if __name__=="__main__":
    bcs.bridge.inputs = inputs
    bcs.bridge.render = render
    with bcs.bridge.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        bcs.bridge.build()
