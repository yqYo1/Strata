// Each half-subgroup owns a row. Retain the original even and odd
// 16-value partials until the last reduction step.
template<int F,int K,int T>
static void pair_row(const Byte* w,const Quantized<K>* x,Route rt,sycl::sub_group sg,
                     float* out,int pos,const int* tok,const int* dst) {
    int g=sg.get_local_linear_id()%8;
    float even[T]={},odd[T]={};
    static_assert(F!=q6soa || K==n);
    const Byte* row=w;
    for(int k=0;k<K/256;++k,w+=(F==q6soa?192:F/8)) {
        sycl::uint4 lo,hi;
        float d,m=0;
        int sc=1,mn=0;
        if constexpr(F==q4) {
            auto p=w+16+32*(g/2);
            lo=(plane(p,false)>>(4*(g%2)))&0x0f0f0f0fu;
            hi=(plane(p+16,false)>>(4*(g%2)))&0x0f0f0f0fu;
            sc=g<4?w[4+g]&63:(w[g]>>6)*16+(w[8+g]&15);
            mn=g<4?w[8+g]&63:(w[4+g]>>6)*16+(w[8+g]>>4);
            d=fp16(w); m=fp16(w+2);
        } else if constexpr(F==q6||F==q6soa) {
            auto codes=[&](int pos) {
                auto low=plane(w+64*(g/4)+32*(g%2)+pos,F==q6 && k%2);
                auto high=plane(w+128+32*(g/4)+pos,F==q6 && k%2);
                return ((low>>(4*((g/2)%2)))&0x0f0f0f0fu) |
                       (((high>>(2*(g%4)))&0x03030303u)<<4);
            };
            lo=codes(0); hi=codes(16);
            d=fp16(F==q6soa?row+1664+2*k:w+208);
            auto scales=F==q6soa?row+1536+16*k:w+192;
            sc=int8_t(scales[2*g]); mn=int8_t(scales[2*g+1]);
        } else {
            static_assert(F==q8);
            lo=plane(w+34*g+2,g%2==0);
            hi=plane(w+34*g+18,g%2==0);
            d=fp16(w+34*g);
        }
        #pragma unroll
        for(int t=0;t<T;++t) {
            const auto& a=x[K==n?tok[rt.first+t]:rt.first+t];
            auto bytes=a.x+k*256+32*g;
            int u=0,v=0;
            #pragma unroll
            for(int j=0;j<4;++j) {
                u+=dot4(lo[j],word(bytes+4*j));
                v+=dot4(hi[j],word(bytes+16+4*j));
            }
            float e=d*(sc*u),o=d*(sc*v);
            if constexpr(F==q6||F==q6soa) {
                e=d*(sc*(u-32*a.sum[16*k+2*g]));
                o=d*(mn*(v-32*a.sum[16*k+2*g+1]));
            }
            if constexpr(F==q4) {
                e-=m*(mn*a.sum[16*k+2*g]);
                o-=m*(mn*a.sum[16*k+2*g+1]);
            }
            even[t]=sycl::fma(e,a.scale[8*k+g],even[t]);
            odd[t]=sycl::fma(o,a.scale[8*k+g],odd[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<T;++t) {
        for(int step=4;step;step/=2) {
            even[t]+=sycl::permute_group_by_xor(sg,even[t],step);
            odd[t]+=sycl::permute_group_by_xor(sg,odd[t],step);
        }
        if(!g) out[(K==n?rt.first+t:dst[rt.first+t])*(K==n?2*rows:n)+pos]=even[t]+odd[t];
    }
}
template<int F,int K>
static void pair_tile(const Byte* w,const Quantized<K>* x,Route rt,sycl::sub_group sg,
                      float* out,int pos,const int* tok,const int* dst) {
    if(rt.width==8) pair_row<F,K,8>(w,x,rt,sg,out,pos,tok,dst);
    else if(rt.width==4) pair_row<F,K,4>(w,x,rt,sg,out,pos,tok,dst);
    else if(rt.width==2) pair_row<F,K,2>(w,x,rt,sg,out,pos,tok,dst);
    else pair_row<F,K,1>(w,x,rt,sg,out,pos,tok,dst);
}

// Matches the device table passed to native_expert_grouped. Staging
// offsets are absolute in the same token and destination arrays.
struct DecodeGroups {
    const unsigned long long* ptr;
    const int* start;
    const int* groups;
    const int* dst;
    const int* tok;
};

template<int D,int G,int U,int K>
static void paired(sycl::queue& q,DecodeGroups plan,int grid,const Quantized<K>* x,float* y) {
    constexpr int width=K==n?2*rows:n;
    constexpr int limit=(K==n||D==q4)?4:8;
    q.parallel_for(sycl::nd_range<1>(grid*width*8,128),[=](sycl::nd_item<1> it)
                   [[sycl::reqd_sub_group_size(16)]] {
        int i=it.get_global_linear_id()/8,pos=i%width;
        auto sg=it.get_sub_group();
        for(int group=i/width;group<*plan.groups;group+=grid) {
            auto base=reinterpret_cast<const Byte*>(plan.ptr[group]);
            int end=plan.start[group+1];
            for(int first=plan.start[group];first<end;) {
                int left=end-first;
                int take=limit==8&&left>=8?8:left>=4?4:left>=2?2:1;
                Route rt{group,first,take};
                if constexpr(K==n) {
                    if(pos<rows) pair_tile<G>(base+pos*G,x,rt,sg,y,pos,plan.tok,plan.dst);
                    else pair_tile<U>(base+rows*G+(pos-rows)*stride_of(U),x,rt,sg,y,pos,plan.tok,plan.dst);
                } else pair_tile<D>(base+rows*(G+stride_of(U))+pos*(D/4),x,rt,sg,y,pos,plan.tok,plan.dst);
                first+=take;
            }
        }
    });
}
