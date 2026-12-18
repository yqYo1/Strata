#include "strata/kernels/cpu/expert_layout.hpp"
#include <cstdio>
#include <string>
using namespace strata::kernels::cpu;
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    std::string error;
    if(!expert_layout_load(argv[1],40,256,error)) {
        std::fprintf(stderr,"%s\n",error.c_str());
        return 2;
    }
    const auto& layout=expert_layout();
    bool mixed=std::string(argv[2])=="mixed";
    if(!layout.native || layout.total!=(mixed?20348665856ULL:21690843136ULL)) return 3;
    for(int i=0;i<40;++i) {
        const auto& f=layout.fmt[i];
        if(i<10 && mixed) {
            if(f.gu_type!=12 || f.up_type!=8 || f.gu_act!=8 || f.act_bytes!=2176 ||
               f.up_off!=589824 || f.down_off!=1703936 ||
               layout.gguf_file.at(3*i).empty() || !layout.gguf_file.at(3*i+1).empty() ||
               !layout.gguf_file.at(3*i+2).empty()) return 4;
        } else if(f.up_type!=-1 || f.up_format()!=f.gu_type || f.down_off!=2*f.up_off) return 5;
        std::printf("%d %d %d %d %zu %zu %zu %zu %zu %zu %zu\n",i,f.gu_type,f.up_format(),
                    f.d_type,layout.offset[i],f.bytes,f.up_off,f.down_off,
                    layout.gguf_off[3*i],layout.gguf_off[3*i+1],layout.gguf_off[3*i+2]);
    }
}
