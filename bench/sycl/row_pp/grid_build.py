"""Compare a 4 by 2 workgroup with the 8 by 1 prefill traversal."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import bcs_build as bcs
from row_service import ROOT, check, git


HEADER = ROOT/"include/strata/sycl/qwen4_row_prefill.hpp"


def render():
    # Generate a private specialization, leaving all other users of the
    # reference product and the G25 binary's existing headers untouched.
    src = HEADER.read_text()
    start = src.index("template<bool down,bool six,int format=0>")
    split = src.index("template<int gate=0,int down=0,int wide=0>", start)
    product = src[start:split].replace("void byte_product(", "void grid_product(")
    old = "id=base+(local%8)*tasks+local/8;"
    check(product.count(old)==1, "original PP traversal")
    product = product.replace(old, """
                // One group of eight spans four 32-row tiles by two strips.
                // Keep both row halves adjacent for each pair of strips.
                int row_tile=(local&3)+((local>>1)&4);
                int column_pair=local>>4;
                id=base+row_tile*tasks+2*column_pair+((local>>2)&1);""")
    wrapper = src[split:src.index("// Build disjoint forward chains", split)]
    wrapper = wrapper.replace("void grouped_bytes(", "void grid_bytes(int mask,")
    for args,bit in (("false,false,gate",1),("true,false,down",2),("true,true,wide",2)):
        name = "byte_product<"+args+">"
        check(wrapper.count(name)==1, name)
        wrapper = wrapper.replace(name, "((mask&"+str(bit)+")?grid_product<"+args+">:"+name+")")
    text = bcs.render()

    def replace(old, new):
        nonlocal text
        check(text.count(old)==1, old)
        text = text.replace(old, new)

    scope = "namespace row_prefill_trial {"
    replace(scope, "namespace strata::sycl_backend::qwen4_row::prefill {\n"+
            product+wrapper+"}\n"+scope)
    replace("    int planes=0;", "    int planes=0, grid=0;\n    long long padded=0;")
    before = "        if(mode==3 || planes==8)"
    replace(before, """
        const char* value=std::getenv("STRATA_ROW_PP_GRID");
        if(!value || *value<'0' || *value>'3' || value[1] || mode!=5 ||
           (planes!=7 && planes!=8)) throw std::runtime_error("PP grid setting");
        grid=*value-'0';
"""+before)
    replace("    s.offset+=rows;", "    s.padded+=g.padded[count];\n    s.offset+=rows;")
    call = "pp::grouped_bytes<gate,down,wide>(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,"
    replace(call, """if constexpr(gate==2)
            pp::grid_bytes<gate,down,wide>(s.grid,q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                                            s.scratch,pp::byte_scratch_words);
        else """+call)
    replace("    int bad=0;", r'''    std::fprintf(stderr,"ROWGRID %d %d %lld\n",s.grid,s.planes,s.padded);
    int bad=0;''')
    return text


def inputs():
    bcs.inputs()
    path = Path(__file__).resolve()
    check(git(ROOT, "show", sys.argv[1]+":"+str(path.relative_to(ROOT)))==path.read_bytes(), path)
    check(git(ROOT, "show", sys.argv[1]+":"+str(HEADER.relative_to(ROOT)))==HEADER.read_bytes(), HEADER)
    old = bcs.bridge.service.BCS_REV
    check(git(ROOT, "show", old+":bench/sycl/row_pp/bcs_build.py")
          ==Path(bcs.__file__).read_bytes(), "original BCS recipe")


if __name__=="__main__":
    bcs.bridge.inputs = inputs
    bcs.bridge.render = render
    with bcs.bridge.LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        bcs.bridge.build()
