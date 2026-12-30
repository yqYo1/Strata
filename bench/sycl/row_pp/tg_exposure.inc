// Diagnostic of host latency visible to the next GPU notification.
// Keep the regular callback and mapped destinations. In a replayed
// layer the issuing thread supplies the rows, without waking the pool.
static bool tg_service(cpu::ExpertPool& pool,Batch& b,int count,int entries,
                       row_tg::exposure::Tape& t) {
    using Tape=row_tg::exposure::Tape;
    const int layer=b.layer;
    const int part=((t.windows-1)+layer)&1;
    const bool replace=t.mode==6 || t.mode==4+part;
    if(!t.windows || t.cursor+entries>Tape::limit || !t.pitch[layer]) return false;
    const auto first=t.cursor;
    ++t.calls;
    t.jobs+=count;
    ++t.parts[part][0];
    t.parts[part][1]+=count;
    t.parts[part][2]+=entries;
    if(t.mode) {
        for(int i=0;i<count;++i) {
            const auto& j=b.jobs[i];
            const auto delta=reinterpret_cast<std::uintptr_t>(j.blob)-t.base[layer];
            if(delta>=256*t.pitch[layer] || delta%t.pitch[layer]) return false;
            const auto e=delta/t.pitch[layer];
            for(int k=0;k<j.nt;++k) {
                const std::uint32_t key[4]={unsigned(t.windows),unsigned(layer),unsigned(e),
                    unsigned((count<<24)|(i<<16)|(j.nt<<8)|k)};
                auto* p=t.data+t.cursor*Tape::width;
                if(t.mode==1) {
                    std::memcpy(p,key,16);
                    std::memcpy(p+16,j.nact[k],Tape::cols);
                } else {
                    if(std::memcmp(p,key,16) || std::memcmp(p+16,j.nact[k],Tape::cols)) {
                        std::fprintf(stderr,"ROWINPUTFAIL %d %d %d %d %zu\n",t.windows,layer,i,k,t.cursor);
                        return false;
                    }
                    ++t.read;
                }
                ++t.cursor;
            }
        }
    } else t.cursor+=entries;
    if(!replace) {
        if(count<=3) split_columns(pool,b,count,false);
        else pool.run_range(count,whole,&b);
        if(b.failed.load()) return false;
        if(t.mode!=1 && t.mode!=2) return true;
    } else ++t.copied_calls;

    auto at=first;
    for(int i=0;i<count;++i) {
        auto& j=b.jobs[i];
        for(int k=0;k<j.nt;++k) {
            auto* p=t.data+at*Tape::width+16+Tape::cols;
            if(replace) {
                std::memcpy(j.out[k],p,Tape::cols);
                ++t.copied;
            } else if(t.mode==1) {
                std::memcpy(p,j.out[k],Tape::cols);
                ++t.written;
            } else {
                if(std::memcmp(p,j.out[k],Tape::cols)) {
                    std::fprintf(stderr,"ROWOUTPUTFAIL %d %d %d %d %zu\n",t.windows,layer,i,k,at);
                    return false;
                }
                ++t.verified;
            }
            ++at;
        }
    }
    return at==t.cursor;
}
