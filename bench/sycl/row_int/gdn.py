"""Private layer-major GDN experiment on the pinned G25 paired register kernel."""


def kernels(path):
    source=path.read_text()

    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(old)
        source=source.replace(old,new)

    edit("template<bool Pair>\ninline void gdn_prefill_register_qk",
         "template<bool Pair, bool Delay=false>\ninline void gdn_prefill_register_qk")
    edit("    auto update = [&](int64_t t, const Inputs& input) {", """
    // Bank t contains dot(t) and output(t-1). Barrier t+1 protects
    // every read at t before the bank is reused at t+2.
    float previous = 0;
    auto publish = [&](int64_t t, int start) {
        if (rg == 0)
            out[(t * HV + head) * S + col] =
                (partial[start+c] + partial[start+CB+c] + partial[start+2*CB+c] +
                 partial[start+3*CB+c]) * sycl::rsqrt(float(S));
    };
    auto update = [&](int64_t t, const Inputs& input) {""")
    edit("""        partial[tid] = dot;
        it.barrier(sycl::access::fence_space::local_space);
        const float sum = partial[c] + partial[CB + c] + partial[2 * CB + c] + partial[3 * CB + c];""",
         """        const int bank = Delay ? int(t&1)*2*RG*CB : 0;
        partial[bank+tid] = dot;
        if constexpr (Delay) partial[bank+RG*CB+tid] = previous;
        it.barrier(sycl::access::fence_space::local_space);
        const float sum = partial[bank+c] + partial[bank+CB+c] + partial[bank+2*CB+c] + partial[bank+3*CB+c];
        if constexpr (Delay) if (t) publish(t-1,bank+RG*CB);""")
    begin=source.index("        partial[RG * CB + tid] = value;")
    end=source.index("    };",begin)
    edit(source[begin:end],"""        if constexpr (Delay) previous = value;
        else {
            partial[RG * CB + tid] = value;
            it.barrier(sycl::access::fence_space::local_space);
            publish(t,RG*CB);
        }
""")
    tail="    for (; t < T; ++t) update(t, load(t));"
    edit(tail,tail+"""
    if constexpr (Delay) {
        const int last = int(T&1)*2*RG*CB;
        partial[last+tid] = previous;
        it.barrier(sycl::access::fence_space::local_space);
        publish(T-1,last);
    }""")
    for name in ("class Qwen4PrefillRegister","\nstatic void qwen4_prefill_register_launch"):
        edit("template<bool Pair>"+(" " if name.startswith("class") else "")+name,
             "template<bool Pair, bool Delay>"+(" " if name.startswith("class") else "")+name)
    edit("partial(2 * RG * CB, cgh);\n        cgh.parallel_for<Qwen4PrefillRegister<Pair>>",
         "partial((Delay ? 4 : 2) * RG * CB, cgh);\n        cgh.parallel_for<Qwen4PrefillRegister<Pair,Delay>>")
    edit("gdn_prefill_register_qk<Pair>(item","gdn_prefill_register_qk<Pair,Delay>(item")
    edit("(variant == 7 || variant == 8)","(variant >= 7 && variant <= 10)")
    for pair in ("true","false"):
        edit("qwen4_prefill_register_launch<"+pair+">","qwen4_prefill_register_launch<"+pair+",false>")
    edit("        if (variant == 7) {","""        if (variant == 9) {
            qwen4_prefill_register_launch<false,true>(stream, state, h, gate, beta, y, T);
        } else if (variant == 10) {
            qwen4_prefill_register_launch<true,true>(stream, state, h, gate, beta, y, T);
        } else if (variant == 7) {""")
    return source


def prefill(source):
    call,=[line.strip() for line in source.splitlines() if line.strip().startswith("qwen4::prefill_gdn(prefill_gdn_mode,")]
    args=call.split(", state,",1)[1]
    block=r"""
                        if (const char* choice=std::getenv("STRATA_ROW_GDN")) {
                            if (*choice<'0' || *choice>'5' || choice[1] || prefill_gdn_mode ||
                                !row_trial || T!=2048 || ZV!=4096 || conv-state!=524288 ||
                                !m.cs->is_in_order() || (ld_y && ld_y<ZV))
                                throw std::runtime_error("row recurrence setup");
                            auto run=[&](int arm) {
                                if (arm==0) { ORIGINAL }
                                else gdn_recurrence_variant(6+arm,state,ARGS
                            };
                            if (*choice!='5') run(*choice-'0');
                            else {
                                const size_t stride=ld_y ? ld_y : ZV;
                                const size_t bytes=size_t(T)*stride*2;
                                std::vector<float> initial(gdn_floats), final_state(gdn_floats), raw(T*ZV);
                                std::vector<uint16_t> half(T*stride);
                                auto copy=[&](auto& host,const void* src) {
                                    m.cs->memcpy(host.data(),src,host.size()*sizeof(host[0])).wait_and_throw();
                                };
                                auto compare=[&](int arm,const char* field,auto& ref,const void* src) {
                                    auto test=ref;
                                    copy(test,src);
                                    for(size_t i=0;i<ref.size();++i) {
                                        if(std::memcmp(&ref[i],&test[i],sizeof(ref[i]))) {
                                            std::fprintf(stderr,"GDN mismatch arm=%d layer=%d chunk=%d %s %zu\n",
                                                         arm,int(l),int(c),field,i);
                                            throw std::runtime_error("row recurrence mismatch");
                                        }
                                    }
                                };
                                copy(initial,state);
                                for(int arm=0;arm<=4;++arm) {
                                    if(arm) m.cs->memcpy(state,initial.data(),gdn_floats*4).wait_and_throw();
                                    m.cs->memset(m.y,255,T*ZV*4);
                                    m.cs->memset(m.y_h,255,bytes);
                                    run(arm);
                                    if(!arm) {
                                        copy(final_state,state);
                                        copy(raw,m.y);
                                        copy(half,m.y_h);
                                        for(float x:final_state) if(!std::isfinite(x)) throw std::runtime_error("state");
                                        for(float x:raw) if(!std::isfinite(x)) throw std::runtime_error("raw");
                                        for(size_t i=0;i<half.size();++i)
                                            if(i%stride<size_t(ZV) ? (half[i]&0x7c00)==0x7c00 : half[i]!=65535)
                                                throw std::runtime_error("half or padding");
                                    } else {
                                        compare(arm,"state",final_state,state);
                                        compare(arm,"raw",raw,m.y);
                                        compare(arm,"half",half,m.y_h);
                                    }
                                }
                            }
                            std::fprintf(stderr,"ROWGDN %c %d %d\n",*choice,int(l),int(c));
                        } else ORIGINAL"""
    return "#include <cmath>\n#include <cstring>\n"+source.replace(call,block.replace("ORIGINAL",call).replace("ARGS",args))
