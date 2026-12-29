"""Unbound PP only. Separate the row classifier from packed-V realignment."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import empty_compare
from dual_unit import LOCK, ROOT, check
from page_compare import replace
from value_compare import compare

HELPER = HERE / "shift_value.inc"
FILES = empty_compare.FILES + tuple(
    str(p.relative_to(ROOT)) for p in (Path(__file__).resolve(), HELPER)
)


def render():
    src = empty_compare.render()
    check(sha256(src.encode()).hexdigest() ==
          "23f7413cf3206fba5636d029dbbe9bb4c68185bc18d56117a3488cdf99446f9b", "skip baseline")

    def edit(old, new):
        nonlocal src
        src = replace(src, old, new)

    # Use the same score, probability, DPAS, empty-row and output paths.
    edit("struct Args {", HELPER.read_text() + "\nstruct Args {")
    edit("bool FourValue=false, bool SharedP=false>",
         "bool FourValue=false, bool SharedP=false, bool Realign=false>")
    edit("const simd<int, 32>& rowsV, int t) {", "const simd<int, 32>& rowsV, int t, unsigned shift=0) {")
    begin = "            simd<int, 128> B;\n#pragma unroll\n            for (int k4 = 0; k4 < 8; ++k4) {"
    edit(begin, """            simd<int, 128> B;
            static_assert(!Realign || (!FAST && FourValue && SharedP && Compact));
            if (Realign && shift != 0u) {
                B = prefill_pv_realign(reinterpret_cast<const int *>(a.vq), rowsV, t, nt, shift);
            } else {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {""")
    edit("            }\n            simd<int, 128> z = 0;\n            simd<float, 128> f0",
         "            }\n            }\n            simd<int, 128> z = 0;\n            simd<float, 128> f0")
    edit("Variant==14181 || Variant==30565", "Variant==14181 || Variant==30565 || "
         "((Variant & 32767u)==14181 && ((Variant>>15)<=3 || (Variant>>15)==7))")
    edit("    constexpr bool counting=Variant==30565;", """    constexpr bool counting=Variant==30565;
    constexpr bool vector_test=(Variant & 32768u)!=0;
    constexpr bool realign=(Variant & 65536u)!=0;
    constexpr bool proof=(Variant & 131072u)!=0;""")
    edit("            int skipped=0;", """            int skipped=0;
            simd<int,4> classes=0;""")
    edit("""                    bool fastv = !(a.dbg & 16);
#pragma unroll
                    for (int g4 = 0; g4 < 8; ++g4) fastv = fastv && contig4(rowsV, 4 * g4);""",
         """                    bool fastv = !(a.dbg & 16);
                    unsigned shift = 0;
                    if constexpr (vector_test) {
                        int offset = realign ? (int(rowsV[0]) & 3) : 0;
                        bool regular = fastv && prefill_pv_regular(rowsV, offset);
                        fastv = regular && offset == 0;
                        if constexpr (realign)
                            if (regular && c0+32*st+32 <= n) shift = unsigned(offset)*8;
                    } else {
#pragma unroll
                        for (int g4 = 0; g4 < 8; ++g4) fastv = fastv && contig4(rowsV, 4 * g4);
                        if constexpr (realign) {
                            int offset = int(rowsV[0]) & 3;
                            if (!fastv && !(a.dbg&16) && offset && c0+32*st+32 <= n &&
                                prefill_pv_regular(rowsV, offset))
                                shift = unsigned(offset)*8;
                        }
                    }
                    if constexpr (proof) {
                        classes[0] += int(fastv);
#pragma unroll
                        for (int j=1;j<=3;++j) classes[j] += int(shift == 8u*j);
                    }""")
    old = next(l for l in src.splitlines() if "else pv_step<false, PL, true," in l)
    edit(old, old.replace(", share_probs>(", ", share_probs, realign>(").replace("rowsV, t);", "rowsV, t, shift);"))
    edit("            // ---- out = O / l", """            if constexpr (proof) {
                if (t==0)
                    block_store<float,4>(a.attn+size_t(n_q)*n_head*HD+4*(qi*a.nkv+kvh),
                                         simd<float,4>(classes));
            }
            // ---- out = O / l""")
    edit("    const bool skip=qwen4_prefill==14181 || count_empty;", """    const unsigned patch=qwen4_prefill>>15;
    if (patch && ((qwen4_prefill&32767u)!=14181 || (patch>3 && patch!=7))) return false;
    const bool skip=qwen4_prefill==14181 || count_empty || patch;""")
    edit("        if (count_empty) launch<2,2,true,30565>",
         """        if (patch==7) launch<2,2,true,243557>(*st,b,nb);
        else if (patch==3) launch<2,2,true,112485>(*st,b,nb);
        else if (patch==2) launch<2,2,true,79717>(*st,b,nb);
        else if (patch==1) launch<2,2,true,46949>(*st,b,nb);
        else if (count_empty) launch<2,2,true,30565>""")
    return src



# Sparse rows spend the same 2051-cell budget. Choose 512 complete
# pages, r cells from one interior page and 3-r cells from the last page.
# Identity order here is logical. The fixture remaps physical pages.
SPARSE = """            if (mode == 1) {
                int tail = i & 3, cut = (i / 4 * 237 + 17) % 512;
                int r = 3 - tail;
                int logical = j;
                if (j >= 4 * cut + r) logical += 4 - r;
                cell = j < 2048 + r ? ((logical / 4) * 15 + (i % 13)) * 4 + logical % 4
                                     : 32764 + j - (2048 + r);
            }"""


# Compare complete device outputs against a separate raw packed
# invocation. The inherited signed-zero check retains its own probes.
CHECK = r"""        pools.k_q=dk.ptr;
        pools.v_q=dv.ptr;
        q.memcpy(result.ptr,init.data(),init.size()*sizeof(float));
        need(qsa_prompt_attn_esimd(dq.ptr,pools,di.ptr,ds.ptr,cap,shape,result.ptr+guard,batch,&q,1),
             "PP independent packed path");
        q.memcpy(out.data(),result.ptr,init.size()*sizeof(float)).wait_and_throw();
        need(!std::memcmp(out.data(),ref.data(),out.size()*sizeof(float)), "PP packed comparison");

        std::vector<int8_t> k_raw(k.size()), v_raw(v.size());
        q.memcpy(k_raw.data(),dk.ptr,k.size());
        q.memcpy(v_raw.data(),dv.ptr,v.size()).wait_and_throw();
        need(k_raw==k && v_raw==v, "packed operand drift");

        q.memset(marks.ptr+guard,0xff,(words+4*traces)*sizeof(float));
        pools.k_q=wk.use(0);
        pools.v_q=wv.use(2);
        need(qsa_prompt_attn_esimd(dq.ptr,pools,di.ptr,ds.ptr,cap,shape,marks.ptr+guard,batch,&q,243557),
             "PP regularity proof");
        q.memcpy(stamp.data(),marks.ptr,stamp.size()*sizeof(float)).wait_and_throw();
        need(!std::memcmp(stamp.data(),ref.data(),(words+guard)*sizeof(float)) &&
             !std::memcmp(stamp.data()+stamp.size()-guard,ref.data()+words+guard,guard*sizeof(float)),
             "PP instrumented comparison");
        int totals[5]={};
        for(int i=0;i<batch;++i) {
            int n=sizes[i*kStepCount+kStepWidth];
            for(int h=0;h<kv_heads;++h) {
                const auto *row=ids.data()+i*cap;
                int want[5]={};
                for(int j=0;j<n;j+=32) {
                    int shift=row[j]&3;
                    bool ok=(j+32<=n || shift==0);
                    // Scalar check from individual page and lane identities.
                    // Inside a page compare directly with its first member.
                    for(int x=0;x<32 && ok;++x) {
                        int start=std::max(0,x-((shift+x)&3));
                        int a=row[j+start<n ? j+start : 0], b=row[j+x<n ? j+x : 0];
                        ok=(b&3)==((shift+x)&3) && pages_map[a/4]==pages_map[b/4];
                    }
                    ++want[ok ? shift : 4];
                }
                if(mode==2 && i>=3 && i<19)
                    need(want[4]==1 && want[(i-3)&3]==1,"broken page control");
                const float *observed=stamp.data()+guard+words+4*(i*kv_heads+h);
                for(int c=0;c<4;++c)
                    need(observed[c]==want[c], "PP class mismatch");
                for(int c=0;c<5;++c) totals[c]+=want[c];
            }
        }
        if (mode==1)
            for(int c:totals) need(c>0,"unvisited PV case");
        std::printf("PV classes %d %d %d %d %d %d\n", mode, totals[0], totals[1], totals[2],
                    totals[3], totals[4]);"""


def fixture():
    src = empty_compare.fixture()

    def edit(a, b):
        nonlocal src
        src = replace(src, a, b)

    edit("1u, 101u, 5989u, 14181u", "14181u, 46949u, 79717u, 112485u")
    edit("""            if (mode == 1)
                cell = j < 2048 ? ((j / 4) * 15 + (i % 13)) * 4 + j % 4 : 32764 + j % 4;""", SPARSE)
    # Step across a page *inside* a group while preserving every expected
    # low two bits. All first tiles must be rejected, all seconds admitted.
    edit("        for(int which=0;which<2;++which)", """        for(int i=3;i<19;++i) {
            int shift=(i-3)&3;
            // Include cuts in the last page after rotating by two or three.
            int cut=i>=15 ? (shift==1 ? 30 : 31) : 1+14*((i-3)/4);
            if (!((shift+cut)&3)) ++cut;
            sizes[i*kStepCount+kStepWidth]=64;
            std::fill_n(ids.begin()+i*cap,cap,-1);
            for(int j=0;j<64;++j)
                ids[i*cap+j]=128*i+shift+j+4*(j>=cut);
        }
        for(int which=0;which<2;++which)""")
    edit("pools.k_q = arm==0 ? dk.ptr : wk.use(0);", "pools.k_q = wk.use(0);")
    edit("pools.v_q = arm==0 ? dv.ptr : wv.use(arm==1?0:2);", "pools.v_q = wv.use(2);")
    edit("arm==0 ? 1u : arm==1 ? 101u : arm==2 ? 5989u : 14181u", "14181u + 32768u * arm")
    edit("if(arm) wk.proof(k,0);", "wk.proof(k,0);")
    edit("if(arm) wv.proof(v,arm==1?0:2);", "wv.proof(v,2);")
    marker = '        std::printf("skipped %d %d %d\\n",mode,traces,skips);'
    edit(marker, CHECK + "\n" + marker)
    return src


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(len(sys.argv) == 2 or sys.argv[2:] == ["--proof-only"], "shift proof option")
        audit_only = len(sys.argv) == 3
        if audit_only:
            sys.argv.pop()  # The shared validator accepts exactly the revision.
        compare(FILES, render, fixture, audit_only=audit_only)
