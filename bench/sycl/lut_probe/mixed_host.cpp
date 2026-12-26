#include "qwen4_row_decode.hpp"
#include "../row_int/slot_owners.hpp"
#include <fstream>
#include <sstream>
#include <vector>

using namespace strata::sycl_backend::qwen4_row;

namespace {
struct Geometry {
    bool mixed;
    size_t blob_bytes(int l) const { return mixed?MixedLayout::stride(l):Layout::stride(l); }
};
struct Slots {
    int layer[4]={4,15,16,32};
    int change=0;
    int slots() const { return 4; }
    size_t slot_room(int slot) const {
        return size_t(int(MixedLayout::stride(layer[slot]))+(slot==2 ? change : 0));
    }
    int slot_of(int l,int e) const {
        for(int i=0;i<4;i++) if(layer[i]==l && e==0) return i;
        return -1;
    }
};
void require(bool ok) { if(!ok) throw std::runtime_error("mixed layout check"); }
template<class F> void reject(F fn) {
    try { fn(); } catch(const std::logic_error&) { return; }
    throw std::runtime_error("unexpected admission");
}
}

void placement(const std::string& root) {
    std::ifstream header(root+"/native_experts.txt");
    std::ifstream rotations(root+"/row-signs.bin",std::ios::binary);
    std::vector<float> signs(Layout::sign_count);
    require(bool(rotations.read(reinterpret_cast<char*>(signs.data()),signs.size()*4)));
    require(rotations.peek()==EOF);
    std::ifstream payload(root+"/experts.bin",std::ios::binary|std::ios::ate);
    MixedLayout::validate(header,payload.tellg(),signs);
    for(bool mixed:{false,true}) {
        Geometry g{mixed};
        row_engine::ExchangeGroups groups;
        groups.init(g);
        int id[40], pool=-1;
        bool seen[40]{};
        for(int i=0;i<40;i++) {
            int l=groups.order[i];
            require(l>=0 && l<40 && !seen[l] && (mixed || i==l));
            seen[l]=true;
            if(groups.first(i)) ++pool;
            else require(l>groups.order[i-1]);
            id[l]=pool;
            require(groups.last(i)==(i==39 || groups.first(i+1)));
        }
        require(pool==(mixed?2:1));
        for(int l=0;l<40;l++) for(int j=0;j<40;j++)
            require((id[l]==id[j])==(g.blob_bytes(l)==g.blob_bytes(j)));
    }
    Slots slots;
    for(int delta:{-256,65536}) {
        slots.change=delta;
        reject([&]{row_engine::SlotOwners bad(slots,true,Geometry{true});});
    }
    slots.change=0;
    row_engine::SlotOwners owners(slots,true,Geometry{true});
    for(int i=0;i<4;i++) {
        int key=slots.layer[i]*256;
        for(int l=0;l<40;l++) {
            int next=l*256+i+1;
            if(MixedLayout::stride(l)!=slots.slot_room(i))
                reject([&]{owners.publish(i,next);});
            else {
                owners.publish(i,next);
                key=next;
            }
            require(owners.matches(&slots,i,key));
        }
    }
}

template<int M>
static void cpu_impl(const Projection& p,const int8_t* a,const float* steps,float* y,bool oracle) {
    decode::Workspace work;
    decode::project_rows<M>(p,work,y,a,steps);
    if(!oracle) return;
    constexpr int lut[]={-22,-16,-12,-9,-7,-5,-3,-1,1,3,5,7,9,12,16,22};
    for(int i=0;i<M;i++) for(int r=0;r<512;r++) {
        int64_t dot=0;
        for(int t=0;t<2048;t++) {
            int block=r/16*64+t/32;
            int nibble=(p.low[64*block+t%32/8*16+r%16]>>(4*(t%8)))&15;
            int c=lut[nibble];
            if(p.tags) {
                int v=p.tags[16*block+r%16];
                c=(v/8)*(2*nibble-15-((v%8+4)%8-4));
            }
            dot+=c*a[i*2048+t];
        }
        require(dot==work.dot[i*512+r]);
    }
}

void cpu(const uint8_t* bytes,int layer,int role,const int8_t* a,const float* steps,
         float* y,int rows,bool oracle) {
    auto p=MixedLayout::projection({bytes,MixedLayout::stride(layer)},layer,role);
    switch(rows) {
        case 1: return cpu_impl<1>(p,a,steps,y,oracle);
        case 2: return cpu_impl<2>(p,a,steps,y,oracle);
        case 4: return cpu_impl<4>(p,a,steps,y,oracle);
        default: throw std::runtime_error("row count");
    }
}

void cpu_chain(const uint8_t* bytes,int layer,const float* signs,const float* input,
               float* output,float* accum,float weight) {
    decode::Workspace work;
    auto rotations=signs+layer*2560;
    decode::decode_prepare(2048,input,rotations,float(1./std::sqrt(2048.)),work.rotated,work.a,work.step);
    cpu(bytes,layer,0,work.a,work.step,work.gate,1,false);
    cpu(bytes,layer,1,work.a,work.step,work.up,1,false);
    decode::decode_handoff(512,work.gate,work.up,work.gate);
    decode::decode_prepare(512,work.gate,rotations+2048,float(1./std::sqrt(512.)),work.rotated,work.a,work.step);
    auto p=MixedLayout::projection({bytes,MixedLayout::stride(layer)},layer,2);
    decode::project_rows<1>(p,work,output,work.a,work.step);
    float whole[2048];
    decode::expert<1,MixedLayout>({bytes,MixedLayout::stride(layer)},layer,
                                  {signs,Layout::sign_count},{input,2048},whole,work);
    require(!std::memcmp(output,whole,sizeof whole));
    for(int i=0;i<2048;i++) {
        require(std::isfinite(output[i]));
        accum[i]=std::fma(weight,output[i],accum[i]);
    }
}
