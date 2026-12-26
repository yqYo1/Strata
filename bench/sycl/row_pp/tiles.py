"""Qwen4 PP only. Reuse the two LV2 query levels across independent QK tiles."""
from hashlib import sha256
from pathlib import Path

BASE = "8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3"
INC = Path(__file__).resolve().with_suffix(".inc")


def render(source):
    if sha256(source.encode()).hexdigest() != BASE:
        raise ValueError("QSA paired NVFP4 prefill source changed")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(old)
        source = source.replace(old, new)

    marker = "template <int QL, int PL, bool NVFP4, unsigned Variant> struct TagEsimdAttn;"
    replace(marker, INC.read_text() + "\n" + marker)
    replace("#include <vector>", "#include <vector>\n#include <memory>\n#include <new>")
    replace("    int dbg;\n};","    int dbg;\n    int* fused_visits=nullptr;\n};")
    marker = "    if (mode == 0 || n_q <= 0) return false;"
    replace(marker, """    if ((std::getenv("STRATA_ROW_PP_QK_AUDIT") || std::getenv("STRATA_ROW_PP_QK_TILES")) &&
        (G!=8 || qwen4_prefill!=1 || mode==0))
        throw std::runtime_error("QK trial requires paired LV2 prefill");
""" + marker)
    marker = "    static_assert(!Variant || (Variant <= 3 && NVFP4 && QL == 2 && PL == 2) ||"
    replace(marker, """    constexpr bool reuse_q = Variant == 9 || Variant == 17 || Variant == 33;
    static_assert(!Variant || ((Variant <= 3 || reuse_q) && NVFP4 && QL == 2 && PL == 2) ||""")
    marker="            for (int c0 = 0; c0 < n; c0 += SS) {"
    replace(marker, """            static_assert(!reuse_q || (!compact && !partial_max && pitch==64));
            int fused_count=0;
""" + marker)
    marker="            // ---- out = O / l"
    replace(marker, """            if constexpr (reuse_q)
                if (a.fused_visits)
                    a.fused_visits[(qi*a.nkv+kvh)*NTH+t]=fused_count;
""" + marker)

    # Tail masks, nonconsecutive physical pages and debug bypasses still
    # use the original per-tile decision. All work-items reach both barriers.
    begin = source.index("#pragma unroll", source.index("simd<int, 32> rowsK = cell_rows("))
    end = source.index("                if constexpr (partial_max)", begin)
    previous = source[begin:end]
    if previous.count("qk_tile<") != 2 or "barrier()" in previous:
        raise ValueError("original QK range")
    replace(previous, """                bool fused = false;
                if constexpr (reuse_q) {
                    fused = !(a.dbg & 18) && c0 + 32 * t + 32 <= n;
#pragma unroll
                    for (int g=0;g<8;g++) fused = fused && contig4(rowsK, 4*g);
                    if (fused) {
                        prefill_qk_consecutive<Variant/8>(a, rowsK, cscale, S_OFF+32*t*64u);
                        ++fused_count;
                    }
                }
                if (!fused) {
""" + previous + "                }\n")
    replace("        if (qwen4_prefill == 1) launch<2, 2, true, 1>(*st, b, nb);", r"""
        if (qwen4_prefill == 1) {
            static const int tiles=[] {
                const char* v=std::getenv("STRATA_ROW_PP_QK_TILES");
                if (!v) return 0;
                if (!(*v=='0'||*v=='1'||*v=='2'||*v=='4') || v[1])
                    throw std::runtime_error("unknown prefill QK tile count");
                return int(*v-'0');
            }();
            static const bool audit=[] {
                const char* v=std::getenv("STRATA_ROW_PP_QK_AUDIT");
                if (!v) return false;
                if (std::strcmp(v,"1")) throw std::runtime_error("invalid QK audit");
                return true;
            }();
            if ((tiles || audit) && (!st->is_in_order() || b.dbg || !tiles))
                throw std::runtime_error("incompatible prefill QK trial");
            std::vector<float> ref;
            const size_t threads=size_t(nb)*b.nkv*NTH;
            auto release=[st](int* p) noexcept {
                // Used only while unwinding. Never free a possibly active target.
                try { st->wait(); sycl::free(p,*st); }
                catch (...) { std::fputs("QK audit cleanup failed\n",stderr); }
            };
            std::unique_ptr<int,decltype(release)> counts(nullptr,release);
            if (audit) {
                ref.resize(size_t(nb)*s.n_head*HD);
                st->memset(b.attn,0xff,ref.size()*sizeof(float));
                launch<2,2,true,1>(*st,b,nb);
                st->memcpy(ref.data(),b.attn,ref.size()*sizeof(float)).wait_and_throw();
                counts.reset(sycl::malloc_device<int>(threads,*st));
                if (!counts) throw std::bad_alloc();
                b.fused_visits=counts.get();
                st->memset(b.fused_visits,0xff,threads*sizeof(int));
                st->memset(b.attn,0xff,ref.size()*sizeof(float));
            }
            if constexpr (G==8) switch (tiles) {
                case 0: launch<2,2,true,1>(*st,b,nb); break;
                case 1: launch<2,2,true,9>(*st,b,nb); break;
                case 2: launch<2,2,true,17>(*st,b,nb); break;
                case 4: launch<2,2,true,33>(*st,b,nb); break;
            }
            else throw std::runtime_error("paired QK requires G=8");
            if (audit) {
                std::vector<float> test(ref.size());
                st->memcpy(test.data(),b.attn,test.size()*sizeof(float)).wait_and_throw();
                std::vector<int> visits(threads);
                st->memcpy(visits.data(),b.fused_visits,threads*sizeof(int)).wait_and_throw();
                sycl::free(counts.release(),*st);
                static_assert(NTH==4 && SS==128);
                unsigned hits[NTH]={};
                for (size_t i=0;i<visits.size();++i) {
                    if (visits[i]<0 || visits[i]>16) throw std::runtime_error("QK count");
                    hits[i%NTH]+=unsigned(visits[i]);
                }
                for (unsigned count:hits)
                    if (nb>=128 && !count) throw std::runtime_error("untested fused QK lane");
                std::fprintf(stderr,"ROWQVISITS %d %lld %u %u %u %u\n",tiles,(long long)nb,
                             hits[0],hits[1],hits[2],hits[3]);
                for (size_t i=0;i<ref.size();i++) {
                    if (!std::isfinite(ref[i]) || std::memcmp(&ref[i],&test[i],sizeof(float))) {
                        std::fprintf(stderr,"ROWQDIFF arm=%d i=%zu ref=%a test=%a\n",
                                     tiles,i,double(ref[i]),double(test[i]));
                        throw std::runtime_error("QK prefill output");
                    }
                }
            }
            if (std::getenv("STRATA_ROW_PP_QK_TILES"))
                std::fprintf(stderr,"ROWQTILES %d %lld %d\n",tiles,(long long)nb,int(audit));
        }""")
    return source
