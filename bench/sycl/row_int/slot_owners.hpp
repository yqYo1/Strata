#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace row_engine {
// The serial server thread lends and refills the same cache. The startup
// profile remains immutable. Keep an inverse map for completed exchanges.
class SlotOwners {
    const void* cache;
    std::vector<int32_t> owners;
    inline static thread_local SlotOwners* current=nullptr;
public:
    template<class Cache> SlotOwners(Cache& source, bool enabled):cache(&source) {
        if(!enabled) return;
        if(current || source.slots()<=0 || source.slots()>10240)
            throw std::logic_error("row slot geometry");
        owners.assign(source.slots(),-1);
        for(int i=0;i<10240;++i) {
            const auto slot=source.slot_of(i/256,i%256);
            if(slot<0) continue;
            if(size_t(slot)>=owners.size() || owners[slot]>=0)
                throw std::logic_error("row startup ownership");
            owners[slot]=i;
        }
        current=this;
    }
    SlotOwners(const SlotOwners&)=delete;
    SlotOwners& operator=(const SlotOwners&)=delete;
    ~SlotOwners() { if(current==this) current=nullptr; }

    void publish(int slot,int key) {
        if(owners.empty()) return;
        if(current!=this || slot<0 || size_t(slot)>=owners.size() ||
           key<0 || key>=10240 || owners[slot]<0 || (key<1280)!=(owners[slot]<1280))
            throw std::logic_error("row invalid exchange");
        owners[slot]=key;
    }

    template<class Cache> static bool matches(const Cache* source,int slot,int key) {
        if(!current) return source->slot_of(key/256,key%256)==slot;
        return current->cache==source && slot>=0 && size_t(slot)<current->owners.size()
            && current->owners[slot]==key;
    }
};
}
