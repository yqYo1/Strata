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
static void cpu_row(bool soa,Pair m,const Matrix& dn,const Activation* inputs,int e,int tok,float* output) {
    alignas(64) float z[rows];
    auto route=soa?route_cpu<q4,32,q6soa>:m.g.stride==q4?
        (m.u.stride==q6?route_cpu<q4,32,q6>:route_cpu<q4,32,q8>):
        (m.u.stride==q6?route_cpu<q8,32,q6>:route_cpu<q8,32,q8>);
    route(m,{e,tok,1},inputs,z);
    Hidden h;
    prepare_cpu(z,h);
    for(int r=0;r<n;++r) {
        auto w=dn.at(e)+r*(dn.stride/4);
        output[r]=dn.stride==q4?projection<q4>(w,h):projection<q6>(w,h);
    }
}
