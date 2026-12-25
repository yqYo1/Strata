"""Skip dead activation sums only in the byte-plane prefill route."""
import fcntl
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from row_pp import bcs_build as bcs
from row_service import ROOT, check, git


HEADER = ROOT/"include/strata/sycl/qwen4_row_prefill.hpp"


def render():
    # The direct product still uses these sums for its bias correction.
    # Only the two-plane product incorporates that bias into the weights.
    src = HEADER.read_text()
    pack = src[src.index("template<bool down,int width"):src.index("static_assert(sizeof(Token)")]
    gather = src[src.index("template<int threads>"):src.index("template<bool down,bool six,int reuse>")]
    wrapper = src[src.index("template<int gate=0,int down=0,int wide=0>"):
                  src.index("// Build disjoint forward chains")]
    lo = pack.index("                    int sum=0;")
    hi = pack.index("            } else if(l<k/32)",lo)
    # This specialization is only for Down, 128 words packed by 256 lanes.
    body = pack[lo:hi]
    body = body[:body.index("#pragma unroll",body.index("else panel->a"))]
    body = body.replace("                    int sum=0;", "                    static_assert(down && width==32 && !cache);")
    body = body.replace("                        sum+=a;\n", "")
    pack = (pack[:lo]+body+"                }\n"+pack[hi:]).replace("void pack(", "void pack_without_sum(")
    gather = gather.replace("void gather(", "void gather_without_sum(")
    line = "        if(l<64) dst.sum[l*8+m]=live?src.sum[l]:0;"
    check(gather.count(line)==1, "column sums")
    gather = gather.replace(line, "")
    wrapper = wrapper.replace("void grouped_bytes(", "void without_sums(int mask,")
    for name,bit in (("gather<128>",1),("pack<true,32,4>",2)):
        call, = [line for line in wrapper.splitlines() if name in line]
        other = call.replace(name, name.replace("<","_without_sum<"))
        wrapper = wrapper.replace(call, f"    if(mask&{bit})"+other+"\n    else"+call)
    text = bcs.render()

    def replace(old, new):
        nonlocal text
        check(text.count(old)==1, old)
        text = text.replace(old, new)

    scope = "namespace row_prefill_trial {"
    replace(scope, "namespace strata::sycl_backend::qwen4_row::prefill {\n"+
            pack+gather+wrapper+"}\n"+scope)
    replace("    int planes=0;", "    int planes=0, sumless=0;\n    long long padded=0;")
    before = "        if(mode==3 || planes==8)"
    replace(before, """
        const char* value=std::getenv("STRATA_ROW_PP_SUMLESS");
        if(!value || *value<'0' || *value>'3' || value[1] || mode!=5 ||
           (planes!=7 && planes!=8)) throw std::runtime_error("PP sumless setting");
        sumless=*value-'0';
"""+before)
    replace("    s.offset+=rows;", "    s.padded+=g.padded[count];\n    s.offset+=rows;")
    call = "pp::grouped_bytes<gate,down,wide>(q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,"
    replace(call, """if constexpr(gate==2)
            pp::without_sums<gate,down,wide>(s.sumless,q,s.layer,g,dt,s.device_signs,panels,1088,y,s.bank,
                                            s.scratch,pp::byte_scratch_words);
        else """+call)
    replace("    int bad=0;", r'''    std::fprintf(stderr,"ROWSUMLESS %d %d %lld\n",s.sumless,s.planes,s.padded);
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
