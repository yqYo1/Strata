        if (qwen4_prefill == 1) {
            static const int layout=[] {
                const char* v=std::getenv("STRATA_ROW_PP_SCORE_LAYOUT");
                if (!v) return 0;
                if (*v<'0' || *v>'7' || v[1])
                    throw std::runtime_error("bad PP SCORE layout");
                return int(*v-'0');
            }();
            static const bool audit=[] {
                const char* v=std::getenv("STRATA_ROW_PP_SCORE_AUDIT");
                if (!v) return false;
                if (std::strcmp(v,"1")) throw std::runtime_error("bad PP SCORE audit");
                return true;
            }();
            if ((layout || audit) && (!st->is_in_order() || b.dbg || !layout))
                throw std::runtime_error("incompatible PP SCORE launch");
            std::vector<float> ref;
            if (audit) {
                ref.resize(size_t(nb)*s.n_head*HD);
                st->memset(b.attn,0xff,ref.size()*sizeof(float));
                launch<2,2,true,1>(*st,b,nb);
                st->memcpy(ref.data(),b.attn,ref.size()*sizeof(float)).wait_and_throw();
                st->memset(b.attn,0xff,ref.size()*sizeof(float));
            }
            if constexpr (G==8) switch (layout) {
                case 0: launch<2,2,true,1>(*st,b,nb); break;
                case 1: launch<2,2,true,65>(*st,b,nb); break;
                case 2: launch<2,2,true,129>(*st,b,nb); break;
                case 3: launch<2,2,true,193>(*st,b,nb); break;
                case 4: launch<2,2,true,257>(*st,b,nb); break;
                case 5: launch<2,2,true,321>(*st,b,nb); break;
                case 6: launch<2,2,true,385>(*st,b,nb); break;
                case 7: launch<2,2,true,449>(*st,b,nb); break;
            }
            else throw std::runtime_error("incompatible GQA layout");
            if (audit) {
                std::vector<float> cur(ref.size());
                st->memcpy(cur.data(),b.attn,cur.size()*sizeof(float)).wait_and_throw();
                for (size_t i=0; i<cur.size(); ++i)
                    if (!std::isfinite(ref[i]) || !std::isfinite(cur[i]) ||
                        std::memcmp(&ref[i],&cur[i],sizeof(float))) {
                        std::fprintf(stderr,"ROWSCOREFAIL %d %lld %zu %a %a\n",layout,
                                     (long long)nb,i,(double)ref[i],(double)cur[i]);
                        throw std::runtime_error("SCORE output changed");
                    }
            }
            if (std::getenv("STRATA_ROW_PP_SCORE_LAYOUT"))
                std::fprintf(stderr,"ROWSCORELAYOUT %d %lld %d\n",layout,(long long)nb,int(audit));
        }
