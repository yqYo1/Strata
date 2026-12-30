// Keep six whole tasks available for each full wave. Workers taking the
// remaining tasks can start their gate/up columns before the slowest
// whole expert finishes. The second run sees a complete hidden vector.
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

static void tg_finish_columns(cpu::ExpertPool& pool,Batch& b,int tasks,int remainder,bool audit) {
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
    pool.run_range(prefix+6,tg_prefix_and_gate,&range);
    if(!b.failed.load() && !small.failed.load()) pool.run_range(6,column_worker<true>,&split);
    if(small.failed.load()) b.failed.store(true);
}

static int tg_dispatch(cpu::ExpertPool& pool,Batch& b,int count,int entries,
                       row_tg::pool_test::Policy& p) {
    ++p.calls;
    p.jobs+=count;
    p.entries+=entries;
    const bool pairs=count>3 && (p.mask&1);
    int tasks=count;
    if(pairs) {
        tasks=0;
        for(int i=0;i<count;++i) tasks+=(b.jobs[i].nt+1)/2;
    }
    const int rem=tasks%6;
    const int tail=(p.mask&2) && tasks>6 && rem<=3 ? rem : 0;
    const bool changed=tasks>count || tail;
    if(p.audit) {
        std::fprintf(stderr,"ROWTGSHAPE %d %d %d %d %d %d\n",b.layer,count,entries,tasks,tail,int(changed));
        for(int i=0;i<count;++i) for(int t=0;t<b.jobs[i].nt;++t)
            std::memset(b.jobs[i].out[t],255,2048*sizeof(float));
    }
    if(changed || p.audit) {
        int at=0;
        for(int i=0;i<count;++i) {
            const int n=b.jobs[i].nt,step=pairs?2:n;
            for(int j=0;j<n;j+=step) b.tasks[at++]={i,j,j+step<n?j+step:n};
        }
        if(at!=tasks) throw std::logic_error("TG ranges");
    }
    if(tasks>count) {
        ++p.paired;
        p.extra+=tasks-count;
    }
    if(tail) {
        ++p.tail[tail];
        tg_finish_columns(pool,b,tasks,tail,p.audit);
    } else if(tasks>count) pool.run_range(tasks,scheduled,&b);
    else if(count<=3) split_columns(pool,b,count,p.audit);
    else pool.run_range(count,whole,&b);
    return tasks;
}
