// Serial decode only. Reuse the partial-wave scheduling cases from
// 2dc0782e41. The joined version can finish each expert independently.
static thread_local TgWave* tg_wave=nullptr;
TgWaveScope::TgWaveScope(TgWave& p) {
    if(tg_wave || !(p.mode==0 || p.mode==1 || p.mode==2 || p.mode==3 ||
                    p.mode==6 || p.mode==7))
        throw std::logic_error("TG schedule");
    tg_wave=&p;
}
TgWaveScope::~TgWaveScope() { tg_wave=nullptr; }

struct TgRange {
    Batch& batch;
    Columns& split;
    int prefix;
};

static void tg_prefix_and_gate(void* data,int i) noexcept {
    auto& r=*static_cast<TgRange*>(data);
    if(i<r.prefix) scheduled(&r.batch,i);
    else column_worker<false>(&r.split,i-r.prefix);
}

// run_range in the pinned pool assigns increasing indices via claim().
// Each Down column depends only on the Gate/Up tiles of its own expert.
// By the first Down claim all producers have been claimed. They never
// depend on a consumer. A failed producer sets failed and still arrives.
struct TgJoined {
    TgRange& range;
    struct alignas(64) Completion { std::atomic<int> value{0}; };
    Completion complete[3]{};
};

static void tg_joined_column(void* data,int i) noexcept {
    auto& jobs=*static_cast<TgJoined*>(data);
    auto& r=jobs.range;
    if(i<r.prefix) {
        scheduled(&r.batch,i);
        return;
    }
    i-=r.prefix;
    const int slices=r.split.slices;
    if(i<6) {
        column_worker<false>(&r.split,i);
        jobs.complete[i/slices].value.fetch_add(1,std::memory_order_acq_rel);
        return;
    }
    i-=6;
    const auto& ready=jobs.complete[i/slices].value;
    while(ready.load(std::memory_order_acquire)!=slices) _mm_pause();
    if(!r.split.batch.failed.load(std::memory_order_relaxed))
        column_worker<true>(&r.split,i);
}

static void tg_finish_columns(cpu::ExpertPool& pool,Batch& b,int tasks,int remainder,bool audit,bool join) {
    cpu::ExpertJobMulti jobs[3];
    const int prefix=tasks-remainder;
    for(int i=0;i<remainder;++i) {
        const Task t=b.tasks[prefix+i];
        const auto& src=b.jobs[t.job];
        auto& dst=jobs[i];
        dst.blob=src.blob;
        dst.nt=t.length();
        for(int u=0;u<dst.nt;++u) {
            dst.nact[u]=src.nact[t.first+u];
            dst.out[u]=src.out[t.first+u];
        }
    }
    Batch small{b.layer,jobs};
    Columns split{small,6/remainder};
    if(audit) std::memset(split.hidden,255,sizeof(split.hidden));
    TgRange range{b,split,prefix};
    if(join) {
        TgJoined joined{range};
        pool.run_range(prefix+12,tg_joined_column,&joined);
    } else {
        pool.run_range(prefix+6,tg_prefix_and_gate,&range);
        if(!b.failed.load() && !small.failed.load()) pool.run_range(6,column_worker<true>,&split);
    }
    if(small.failed.load()) b.failed.store(true);
}

static void tg_dispatch(cpu::ExpertPool& pool,Batch& b,int count,TgWave& p) {
    if(count<=3) {
        ++p.split[count-1];
        split_columns(pool,b,count,p.poison);
        return;
    }
    const bool pairs=(p.mode&1)!=0;
    int tasks=count;
    if(pairs) {
        tasks=0;
        for(int i=0;i<count;++i) tasks+=(b.jobs[i].nt+1)/2;
    }
    const int rem=tasks%6;
    const int tail=(p.mode&2) && tasks>6 && rem<=3 ? rem : 0;
    if(!tail && tasks==count) {
        ++p.whole;
        pool.run_range(count,whole,&b);
        return;
    }
    int at=0;
    for(int i=0;i<count;++i) {
        const int n=b.jobs[i].nt, step=pairs?2:n;
        for(int j=0;j<n;j+=step) b.tasks[at++]={i,j,std::min(j+step,n)};
    }
    if(at!=tasks) throw std::logic_error("TG schedule size");
    if(tasks>count) {
        ++p.paired;
        p.extra+=tasks-count;
    }
    if(tail) {
        ++p.partial[tail-1];
        const bool join=(p.mode&4)!=0;
        p.joined+=join;
        tg_finish_columns(pool,b,tasks,tail,p.poison,join);
    } else pool.run_range(tasks,scheduled,&b);
}
