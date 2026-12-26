// Inserted in Niko G25 qsa_prompt_attn_esimd.dp.cpp after its QK helper.
// Only the paired LV2 NVFP4 Qwen4 prefill path uses this loop. Read each
// pair of Q blocks from SLM once per Tiles independent eight-key products.
// K stores four consecutive cells per selected index, not 32 consecutive
// cells. Each half of an eight-cell tile has its own physical base.
template<int Tiles>
SYCL_ESIMD_FUNCTION inline void prefill_qk_consecutive(
        const Args& a, const simd<int,32>& rows, const simd<float,16>& cscale,
        uint32_t dst) {
    static_assert(G==8 && (Tiles==1 || Tiles==2 || Tiles==4));
    const auto* code=reinterpret_cast<const uint8_t*>(a.kq);
    const auto* scale=reinterpret_cast<const uint32_t*>(a.ks);
#pragma unroll
    for(int tile=0;tile<4;tile+=Tiles) {
        simd<float,64> scores[Tiles];
#pragma unroll
        for(int i=0;i<Tiles;i++) scores[i]=0.f;
#pragma unroll 1
        for(int half=0;half<2;half++) {
            simd<uint8_t,256> groups[2*Tiles];
            simd<float,64> steps[Tiles];
#pragma unroll
            for(int i=0;i<Tiles;i++) {
                simd<uint32_t,16> units;
#pragma unroll
                for(int g=0;g<2;g++) {
                    const int start=rows[8*(tile+i)+4*g];
                    groups[2*i+g]=sycl::ext::intel::experimental::esimd::
                        lsc_load_2d<uint8_t,32,4,2,false,false>(
                            code,127u,SURF_H,127u,64*half,start);
#pragma unroll
                    for(int r=0;r<4;r++)
                        units.template select<2,1>(8*g+2*r)=
                            block_load<uint32_t,2>(scale+4*size_t(start+r)+2*half);
                }
                steps[i]=ue4m3_to_f32_half_simd<64>(units.template bit_cast_view<uint8_t>().read());
            }
#pragma unroll 1
            for(int part=0;part<4;part++) {
                const auto addr=QT_OFF+uint32_t(half*4+part)*1024u;
                const simd<int,128> high=slm_block_load<int,128>(addr);
                const simd<int,128> low=slm_block_load<int,128>(addr+512u);
                const int offset=32*(part/2)+4*(part%2);
#pragma unroll
                for(int i=0;i<Tiles;i++) {
                    simd<uint32_t,32> packed;
#pragma unroll
                    for(int g=0;g<2;g++) {
                        auto q=groups[2*i+g].template bit_cast_view<uint32_t>();
#pragma unroll
                        for(int r=0;r<4;r++)
                            packed.template select<4,1>(16*g+4*r)=q.template select<4,1>(offset+8*r);
                    }
                    auto bytes=unpack_nvfp4_pairs<128>(packed.template bit_cast_view<uint8_t>().read());
                    const simd<int,64> key=bytes.template bit_cast_view<int>().read();
                    const simd<int,128> z=0;
                    const simd<int,128> hi=dpas8(z,high,key);
                    const simd<int,128> lo=dpas8(z,low,key);
                    simd<float,128> prod=hi*254+lo;
                    // Keep both subproducts and rounding points in the original order.
#pragma unroll
                    for(int r=0;r<8;r++) {
#pragma unroll
                        for(int side=0;side<2;side++) {
                            const simd<float,8> v=prod.template select<8,1>(16*r+8*side);
                            const float d=steps[i][8*r+2*part+side];
                            scores[i].template select<8,1>(8*r)+=v*d;
                        }
                    }
                }
            }
        }
#pragma unroll
        for(int i=0;i<Tiles;i++) {
            simd<float,128> out=0.f;
#pragma unroll
            for(int r=0;r<8;r++) {
                simd<float,16> v=0.f;
                v.template select<8,1>(0)=scores[i].template select<8,1>(8*r);
                out.template select<16,1>(16*r)=v*cscale+0.f;
            }
            slm_block_store<float,128>(dst+uint32_t(tile+i)*512u,out);
        }
    }
}
