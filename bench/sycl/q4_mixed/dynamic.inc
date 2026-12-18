struct DevicePlan {
    int counts[4],start[jobs+1],dst[jobs],tok[jobs],pad;
    unsigned long long ptr[jobs],ptr2[jobs];
    int start2[jobs+1];
};
static_assert(offsetof(DevicePlan,ptr)==198*4 && offsetof(DevicePlan,start2)==454*4);
static gpu::DecodeGroups groups(DevicePlan* p,bool staged) {
    return {staged?p->ptr2:p->ptr,staged?p->start2:p->start,
            p->counts+(staged?2:0),p->dst,p->tok};
}
