#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <array>
#include <span>

// Views borrow both mappings. A layer is laid out as 256 consecutive
// [gate | up | down] blobs, with no row-stride assumption between roles.
namespace unbound {
struct Projection {
    std::span<const uint8_t> data;
    uint32_t type;
    size_t bytes() const { return data.size()/256; }
    std::span<const uint8_t> expert(size_t i) const {
        if(i>=256) throw std::out_of_range("expert");
        return data.subspan(i*bytes(),bytes());
    }
};
struct Layer {
    std::array<Projection,3> roles;
    size_t bytes() const { return roles[0].bytes()+roles[1].bytes()+roles[2].bytes(); }
    void pack(size_t first,size_t count,std::span<uint8_t> dst) const {
        if(first>256 || count>256-first || dst.size()!=bytes()*count)
            throw std::out_of_range("expert batch");
        for(size_t i=first;i<first+count;++i) {
            for(const auto& role:roles) {
                auto src=role.expert(i);
                std::memcpy(dst.data(),src.data(),src.size());
                dst=dst.subspan(src.size());
            }
        }
    }
};
inline void check(const strata::TensorInfo& t,int role,uint32_t kind,uint64_t available) {
    const auto& s=t.shape;
    const uint64_t bytes=strata::tensor_payload_bytes(t);
    if(t.type!=kind || s.size()!=3 || s[0]!=(role==2?512:2048) ||
       s[1]!=(role==2?2048:512) || s[2]!=256 || !bytes || t.offset%32 ||
       t.offset>available || bytes>available-t.offset)
        throw std::invalid_argument(t.name);
}
class Weights {
    strata::GgufFile trunk,source;
public:
    Weights(const char* packed,const char* original):trunk(packed),source(original) {}
    Layer layer(int l,bool mixed,bool raw_up=false) const {
        if(l<0 || l>=40) throw std::out_of_range("layer");
        Layer result{};
        const char* names[]={"gate","up","down"};
        for(int role=0;role<3;++role) {
            const bool raw=l<10 && ((mixed && role==0) || (raw_up && role==1));
            const auto& file=raw?source:trunk;
            const auto name="blk."+std::to_string(l)+".ffn_"+names[role]+"_exps.weight";
            const auto* t=file.find(name);
            if(!t || file.data_start()>file.file_size()) throw std::invalid_argument(name);
            const bool six=l<4 || l==7 || l==31 || l==35;
            const uint32_t kind=raw && role==1?14:l==39?8:(role==2?(six?14:12):(l<10&&!raw?8:12));
            check(*t,role,kind,file.file_size()-file.data_start());
            result.roles[role]={{file.tensor_data(*t),strata::tensor_payload_bytes(*t)},kind};
        }
        return result;
    }
};
} // namespace unbound
