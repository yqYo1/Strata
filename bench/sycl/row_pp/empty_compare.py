"""PP-only test of the last empty 32-cell P.V tiles at an actual sparse width of 2051."""

import fcntl
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import share_compare
from dual_unit import LOCK, ROOT, check
from page_compare import replace
from value_compare import compare

FILES = share_compare.FILES + (str(Path(__file__).resolve().relative_to(ROOT)),)


def render():
    src = share_compare.render()
    check(
        sha256(src.encode()).hexdigest() == "2a50fd362e16c4a05dc7d317dcff2248537e9992753ab7235db8c61fda9082c7",
        "cooperative probabilities",
    )

    def edit(old, new):
        nonlocal src
        src = replace(src, old, new)

    # The counting specialization only targets a fixture with a separate
    # marker area. No arguments or storage change on any timed path.
    edit(
        "const unsigned share=qwen4_prefill>>11;",
        """// Preserve both requests before value_rows normalizes the shape flag to 1.
    const bool count_empty=qwen4_prefill==30565;
    const bool skip=qwen4_prefill==14181 || count_empty;
    const unsigned share=skip ? 2 : qwen4_prefill>>11;""",
    )
    edit(
        "if (share==3) launch<2,2,true,8037>",
        """if (count_empty) launch<2,2,true,30565>(*st,b,nb);
        else if (skip) launch<2,2,true,14181>(*st,b,nb);
        else if (share==3) launch<2,2,true,8037>""",
    )
    edit("(Variant>>11)<=3", "((Variant>>11)<=3 || Variant==14181 || Variant==30565)")
    edit(
        "constexpr bool share_probs=(Variant & 4096u)!=0;",
        """constexpr bool share_probs=(Variant & 4096u)!=0;
    constexpr bool skip_empty=(Variant & 8192u)!=0;
    constexpr bool counting=Variant==30565;
    static_assert(!skip_empty || (share_probs && !share_rows && G==8 && NTH==4 && SS==128));""",
    )
    marker = "            for (int c0 = 0; c0 < n; c0 += SS) {"
    edit(marker, "            int skipped=0;\n            float before=1.f;\n" + marker)
    marker = "                simd<float, 16> lsum = 0.0f;"
    edit(
        marker,
        """                if constexpr(counting) {
                    if(c0==128) before=float(O[0]);
                }
""" + marker,
    )
    # All work-items see the same n. The first nonempty tile always runs.
    # Barrier, max reduction and probability stores remain unconditional.
    marker = "                for (int st = 0; st < 4; ++st) {"
    edit(
        marker,
        marker + """
                    if constexpr(skip_empty) {
                        if(c0+32*st>=n) {
                            if constexpr(counting) skipped+=4-st;
                            // Empty tiles still add positive zero in the
                            // original if alpha has underflowed.
                            O+=0.f;
                            break;
                        }
                    }""",
    )
    marker = "            // ---- out = O / l"
    edit(
        marker,
        """            if constexpr(counting) {
                if(t==0) {
                    simd<float,4> v;
                    v[0]=float(qi); v[1]=float(kvh); v[2]=float(skipped); v[3]=before;
                    block_store<float,4>(a.attn+size_t(n_q)*n_head*HD+4*(qi*a.nkv+kvh),v);
                }
            }
""" + marker,
    )
    check(
        src.index("const bool count_empty=") < src.index("if (value_rows) qwen4_prefill = 1;")
        < src.index("if (count_empty) launch"),
        "preserve counter dispatch before shape validation",
    )
    return src


# n=128 has a negative partial sum. With the same first 128 cells
# followed by a large positive score, alpha becomes zero at c0=128.
# A separate row of width 2048 exercises the no-skip control.
STRESS = r"""    if(mode==2) {
        for(int i=0;i<3;++i) {
            int n=i==0 ? 128 : i==1 ? 129 : 2048;
            sizes[i*kStepCount+kStepWidth]=n;
            std::fill_n(ids.begin()+i*cap,cap,-1);
            for(int c=0;c<n;++c) ids[i*cap+c]=(i==1 && c==128)?20004:20000;
            std::fill_n(query.begin()+size_t(i)*heads*hd,heads*hd,1.f);
        }
        for(int which=0;which<2;++which)
            for(int h=0;h<2;++h) {
                const int row=(pages_map[5000+which]*2+h)*4;
                std::fill_n(ks.begin()+row*16,16,56);
                std::fill_n(vs.begin()+row*16,16,56);
                std::fill_n(k.begin()+row*128,128,which?119:-1);
                std::fill_n(v.begin()+row*128,128,which?0:-1);
            }
    }
"""


AUDIT = r"""    if(turn<0) {
        constexpr int kv_heads=2;
        const int traces=kv_heads*batch;
        std::vector<float> stamp(init.size()+4*traces,-98765.f);
        std::fill_n(stamp.begin()+guard,words+4*traces,NAN);
        Buffer<float> marks(q,stamp);
        pools.k_q=wk.use(0);
        pools.v_q=wv.use(2);
        need(qsa_prompt_attn_esimd(dq.ptr,pools,di.ptr,ds.ptr,cap,shape,marks.ptr+guard,batch,&q,30565),
             "PP empty counters");
        q.memcpy(stamp.data(),marks.ptr,stamp.size()*sizeof(float)).wait_and_throw();
        auto bits=[](float v) {
            uint32_t w;
            std::memcpy(&w,&v,sizeof(w));
            return w;
        };
        if(mode==2) {
            for(int i=0;i<3;++i) for(int h=0;h<2;++h) {
                const float *v=stamp.data()+words+guard+4*(i*kv_heads+h);
                const size_t loc=guard+(size_t(i)*heads+8*h)*hd;
                std::printf("zero %d %d %a %a %a %08x %08x %08x\n",i,h,
                            double(v[0]),double(v[1]),double(v[2]),bits(v[3]),bits(ref[loc]),bits(stamp[loc]));
            }
        }
        for(size_t j=0;j<words+guard;++j) if(bits(stamp[j])!=bits(ref[j])) {
            std::printf("counted mismatch %zu %08x %08x\n",j,bits(stamp[j]),bits(ref[j]));
            break;
        }
        need(!std::memcmp(stamp.data(),ref.data(),(words+guard)*sizeof(float)) &&
             !std::memcmp(stamp.data()+stamp.size()-guard,ref.data()+words+guard,guard*sizeof(float)),
             "PP counted result");
        int skips=0;
        for(int i=0;i<batch;++i) {
            const int n=sizes[i*kStepCount+kStepWidth];
            const int expected=4*((n+127)/128)-(n+31)/32;
            for(int h=0;h<kv_heads;++h) {
                const float *v=stamp.data()+words+guard+4*(i*kv_heads+h);
                need(v[0]==i && v[1]==h && v[2]==expected,"PP empty trace");
                if(mode==2 && i==1)
                    need(bits(v[3])==0x80000000u,"PP signed zero before second partial");
                skips+=expected;
            }
        }
        if(mode==2) {
            for(int j=0;j<heads*hd;++j) {
                need(ref[guard+j]<0.f,"PP first partial");
                float z=ref[guard+heads*hd+j];
                need(bits(z)==0u,"PP rescaled zero");
            }
        } else need(skips==(mode?12288:6144),"PP full shape skips");
        std::printf("skipped %d %d %d\n",mode,traces,skips);
        return;
    }"""


def fixture():
    src = share_compare.fixture()
    check(
        sha256(src.encode()).hexdigest() == "cff1e7d068e947bb9ae547dc7bd69b5650474bbacc27b873c196ce2b32ab6540",
        "cooperative fixture",
    )

    def edit(old, new):
        nonlocal src
        src = replace(src, old, new)

    # Packed, linear, prepared four-cell V with shared P, and the same
    # prepared layout with the empty-tail shortcut. Include both expansions.
    edit('std::fprintf(stderr, "PV error:', 'std::fprintf(stdout, "PV error:')
    edit("1893u, 3941u, 5989u, 8037u", "1u, 101u, 5989u, 14181u")
    edit("pools.k_q=wk.use((orient>>7)&1);", "pools.k_q=orient==1 ? dk.ptr : wk.use((orient>>7)&1);")
    edit("pools.v_q=wv.use((orient>>7)&2);", "pools.v_q=orient==1 ? dv.ptr : wv.use((orient>>7)&2);")
    # The earlier four-cell fixture always expands both operands.
    # Raw mode instead reads and verifies the original packed buffers.
    edit(
        "wk.proof(k,(orient>>7)&1);",
        """if(orient!=1) wk.proof(k,(orient>>7)&1);
    else {
        std::vector<int8_t> k_raw(k.size()), v_raw(v.size());
        queue.memcpy(k_raw.data(),dk.ptr,k.size()).wait_and_throw();
        queue.memcpy(v_raw.data(),dv.ptr,v.size()).wait_and_throw();
        need(k_raw==k && v_raw==v,"packed operands");
    }""",
    )
    edit("wv.proof(v,(orient>>7)&2);", "if(orient!=1) wv.proof(v,(orient>>7)&2);")
    edit("2048 + i % 4", "2051")
    marker = "    Buffer<int32_t> dt(q, pages_map), di(q, ids), ds(q, sizes);"
    edit(marker, STRESS + marker)
    edit("pools.k_q = wk.use(0);", "pools.k_q = arm==0 ? dk.ptr : wk.use(0);")
    edit("pools.v_q = wv.use(2);", "pools.v_q = arm==0 ? dv.ptr : wv.use(arm==1?0:2);")
    edit("1893 + 2048 * arm", "arm==0 ? 1u : arm==1 ? 101u : arm==2 ? 5989u : 14181u")
    edit("wk.proof(k,0);", "if(arm) wk.proof(k,0);")
    edit("wv.proof(v,2);", "if(arm) wv.proof(v,arm==1?0:2);")
    edit("    if (turn < 0)\n        return;", AUDIT)
    return src


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare(FILES, render, fixture)
