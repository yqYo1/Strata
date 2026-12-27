// Private G25 trial, loaded once, no layout or activation change outside
// the selected Qwen4 drafter projections.
#include "draft_split.hpp"
#include <array>
#include <bit>

namespace row_tg::draft_projection {
static int option(const char *key, char top) {
    const char* p=std::getenv(key);
    if (!p) return 0;
    if (p[0] < '0' || p[0] > top || p[1])
        throw std::invalid_argument(key);
    return p[0]-'0';
}
static int mode() {
    static const int value=option("STRATA_ROW_DRAFT_SPLIT",'3');
    return value;
}
static bool audit() {
    static const bool value=option("STRATA_ROW_DRAFT_AUDIT",'1');
    return value;
}

struct Matrix {
    std::string name;
    uint64_t offset;
    uint64_t bytes;
    int rows;
    int cols;
};

// Keep signatures independent of Dflash2Drafter's private types.
// The tensors must each occupy their own complete range.
template<class List> static std::array<Matrix,15> selected(const List& items, uint64_t total) {
    if (total!=222647296 || items.size()!=81)
        throw std::runtime_error("unexpected DFlash2 tensor index");
    std::array<Matrix,15> out{};
    int p=0;
    for(int l=0;l<5;++l) {
        for(auto role : {"gate","up","down"}) {
            bool down = std::string_view(role)=="down";
            if(!(mode()&(down ? 2 : 1)))continue;
            auto& m=out.at(p++);
            m.name="layers."+std::to_string(l)+".mlp."+role+"_proj.weight";
            m.rows=down ? 2048:6144;
            m.cols=down ? 6144:2048;
            m.bytes=uint64_t(m.rows)*m.cols/32*18;
            int count=0;
            for(const auto& t:items) {
                if(t.name==m.name){
                    if(t.dtype!="q4_0"||t.rows!=m.rows||t.cols!=m.cols||t.bytes!=m.bytes||
                       t.off%16||t.off>total||m.bytes>total-t.off)
                        throw std::runtime_error("split projection layout");
                    m.offset=t.off;
                    ++count;
                }
            }
            if(count!=1)throw std::runtime_error("split projection count");
            for(const auto& t:items)
                if(t.name!=m.name && t.off<m.offset+m.bytes && m.offset<t.off+t.bytes)
                    throw std::runtime_error("split projection overlap");
        }
    }
    return out;
}

static void load(sycl::queue& q, const Matrix& m, const uint8_t* src, uint8_t* tmp, uint8_t* out) {
    int blocks=m.cols/32;
    int n=m.rows*blocks;
    q.memcpy(tmp,src,m.bytes).wait_and_throw();
    q.parallel_for(sycl::range<1>(n),[=](sycl::id<1> idx){
        const int i=int(idx[0]);
        int row=i/blocks;
        const auto* raw=tmp+18*i;
        const int lane=row%16, tile=(row/16)*blocks+i%blocks;
        auto* unit=out+16*n+tile*32+2*lane;
        unit[0]=raw[0];
        unit[1]=raw[1];
        // Q4_0's two halves share the same source byte.
#pragma unroll
        for(int b=0;b<16;++b) {
            const int j=(b*2)%16;
            const int shift=b<8 ? 0 : 4;
            const int low=((raw[2+j]>>shift)&15)^8;
            const int high=((raw[3+j]>>shift)&15)^8;
            out[256*tile+(b/4)*64+lane*4+b%4]=uint8_t(low|(high<<4));
        }
    }).wait_and_throw();
    if(audit()) {
        const auto host=split_pack(std::vector<uint8_t>(src,src+m.bytes),m.rows,m.cols);
        std::vector<uint8_t> actual(m.bytes);
        q.memcpy(actual.data(),out,m.bytes).wait_and_throw();
        if(actual!=host) throw std::runtime_error("split device bytes");
        // Recover the GGUF value by row and K offset. Check signs, both
        // nibble positions and the half-scale separately from split_pack.
        for(int row=0;row<m.rows;++row) {
            for(int block=0;block<blocks;++block) {
                const auto* raw=src+18*(row*blocks+block);
                int tile=row/16*blocks+block;
                int lane=row%16;
                const auto* scale=actual.data()+m.rows*m.cols/2+32*tile+2*lane;
                if(std::memcmp(raw,scale,2)!=0)
                    throw std::runtime_error("split device scale");
                for(int k=0;k<32;++k){
                    int want=int((raw[2+k%16]>>(4*(k/16)))&15)-8;
                    int index=tile*256+k/8*64+4*lane+(k%8)/2;
                    int nibble=int((actual[index]>>(4*(k%2)))&15);
                    int got=nibble<8?nibble:nibble-16;
                    if(got!=want) throw std::runtime_error("split device level");
                }
            }
        }
    }
}

static void candidates(int n, int ndraft, const int32_t* data) {
    if(!audit()) return;
    std::string report="ROWDRAFTNEXT "+std::to_string(n)+" "+std::to_string(ndraft);
    for(int j=0;j<ndraft;++j)
        report+=" "+std::to_string(data[j])+" "+std::to_string(std::bit_cast<uint32_t>(data[16+j]));
    std::fprintf(stderr,"%s\n",report.c_str());
}
}  // namespace row_tg::draft_projection
