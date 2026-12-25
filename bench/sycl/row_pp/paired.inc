// One thread owns two adjacent output strips of the same expert and role.
// Keep both byte planes separate until the final integer reconstruction.
    constexpr int reuse=4, pairs=down?64:16, tasks=roles*pairs;
    constexpr int groups=(down?512:2048)/32;
    using Tile=esimd::simd<int32_t,128>;
    auto props=sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    q.parallel_for(sycl::nd_range<1>(group.padded[group.count]/32*tasks,8),props,
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id();
        int block=id/(8*tasks)*(8*tasks);
        if(block+8*tasks<=group.padded[group.count]/32*tasks) {
            int local=id-block;
            id=block+(local%8)*tasks+local/8;
        }
        int strip=2*(id%pairs), role=down?2:(id%tasks)/pairs;
        int j=id/tasks*32, e=group.owner(j);
        int r=j-group.padded[e]+group.offset[e];
        if(r>=group.offset[e+1]) return;
        auto p=panels+j/8;
        auto low=scratch+2*(roles*e+(down?0:role))*words;
        auto high=low+words;
        Tile acc[2][reuse],upper[2][reuse];
#pragma unroll
        for(int n=0;n<2;++n) {
#pragma unroll
            for(int b=0;b<reuse;++b) acc[n][b]=upper[n][b]=0;
        }
        for(int t=0;t<groups;++t) {
            esimd::simd<int32_t,64> a[reuse];
#pragma unroll
            for(int b=0;b<reuse;++b) a[b]=esimd::block_load<int32_t,64>(p[b].a+64*t);
#pragma unroll
            for(int n=0;n<2;++n) {
                int w=(strip+n)*groups+t;
                constexpr int hw=format==2?64:128;
                auto lo=esimd::block_load<uint32_t,128>(low+128*w);
                auto hi=esimd::block_load<uint32_t,hw>(high+hw*w);
#pragma unroll
                for(int b=0;b<reuse;++b) {
                    acc[n][b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        Precision::u8,Precision::s8>(acc[n][b],lo,a[b]);
                    upper[n][b]=esimd::xmx::dpas<8,8,int32_t,int32_t,uint32_t,int32_t,
                        (format==2?Precision::s4:Precision::s8),Precision::s8>(upper[n][b],hi,a[b]);
                }
            }
        }
        auto base=group.weight[e]+role*Layout::gate_bytes;
        auto tags=base+Layout::weights/2+(six?Layout::weights/4:0);
        auto units=reinterpret_cast<const uint16_t*>(tags+Layout::tag_bytes);
#pragma unroll
        for(int n=0;n<2;++n) {
            auto unit=esimd::block_load<uint16_t,16>(units+(strip+n)*16);
            auto scale=esimd::convert<float>(unit.template bit_cast_view<sycl::half>().read());
#pragma unroll
            for(int b=0;b<reuse;++b) {
                acc[n][b]+=256*upper[n][b];
                auto steps=esimd::block_load<float,8>(p[b].step);
#pragma unroll
                for(int m=0;m<8;++m) {
                    int row=r+b*8+m;
                    if(!down || row<group.offset[e+1]) {
                        esimd::simd<int32_t,16> v=acc[n][b].template select<16,1>(16*m);
                        esimd::simd<float,16> y=(esimd::convert<float>(v)*scale)*float(steps[m]);
                        auto dst=down?output+row*2048:(role?p[b].up:p[b].gate)+m*512;
                        esimd::block_store<float,16>(dst+(strip+n)*16,y);
                    }
                }
            }
        }
    });
}
