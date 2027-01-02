// TG host consumer of the 514-word input published by tg_prepared.hpp.
// Include from inside the private prepared service after the row declarations.
inline void receive(const void* ptr,int8_t* codes,float& step) {
    const auto* bytes=static_cast<const uint8_t*>(ptr);
    uint32_t invalid;
    std::memcpy(&invalid,bytes+2052,4);
    std::memcpy(&step,bytes+2048,4);
    if(invalid || !std::isfinite(step) || step<0.f)
        throw std::range_error("invalid TG prepared input");
    std::memcpy(codes,bytes,2048);
}

template<int N>
inline void read_rows(cpu::ExpertJobMulti& j,int first,int layer,decode::Input<N>& input) {
    input.layer=layer;
    for(int r=0;r<N;++r)
        receive(j.nact[first+r],input.a+r*2048,input.step[r]);
}
