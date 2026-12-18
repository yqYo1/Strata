struct DevicePlan {
    int counts[4],start[jobs+1],dst[jobs],tok[jobs],pad;
    unsigned long long ptr[jobs],ptr2[jobs];
    int start2[jobs+1];
};
static_assert(offsetof(DevicePlan,ptr)==198*4 && offsetof(DevicePlan,start2)==454*4);
static DecodeGroups groups(DevicePlan* p,bool staged) {
    return {staged?p->ptr2:p->ptr,staged?p->start2:p->start,
            p->counts+(staged?2:0),p->dst,p->tok};
}
static int owner(int mode,int e) {
    // Resident, staged or CPU. Staging data is already present for this test.
    switch(mode) {
        case 0:return 0;
        case 1:return e%2?2:0;
        case 2:return e%3;
        case 3:return 2;
        default:return e%2?1:2;
    }
}
static DevicePlan make_plan(int mode,int cap,const int* ids,const Byte* base,int stride) {
    DevicePlan p{};
    for(int part=0;part<2;++part) {
        auto count=p.counts+2*part;
        auto start=part?p.start2:p.start;
        auto ptr=part?p.ptr2:p.ptr;
        bool seen[32]={};
        for(int i=0;i<cap;++i) {
            int e=ids[i];
            if(seen[e]||owner(mode,e)!=part) continue;
            seen[e]=true;
            ptr[*count]=(unsigned long long)(base+e*stride);
            start[(*count)++]=p.counts[1];
            for(int j=i;j<cap;++j) if(ids[j]==e) {
                int off=p.counts[1]++;
                p.dst[off]=j;
                p.tok[off]=j/8;
            }
        }
        start[*count]=p.counts[1];
    }
    return p;
}
static void cpu_row(Pair m,const Matrix& dn,const Activation* inputs,int e,int tok,float* output) {
    alignas(64) float z[rows];
    route_cpu<q4,32>(m,{e,tok,1},inputs,z);
    Hidden h;
    prepare_cpu(z,h);
    for(int r=0;r<n;++r) {
        auto w=dn.at(e)+r*(dn.stride/4);
        output[r]=dn.stride==q4?projection<q4>(w,h):projection<q6>(w,h);
    }
}
