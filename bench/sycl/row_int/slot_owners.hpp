#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace row_engine {
// Keep first-seen group order and ascending layers within a group. The
// rows with a matching physical size need not be adjacent in the model.
struct ExchangeGroups {
    int order[40]{};
    std::int64_t bytes[40]{};

    template<class Layout> void init(const Layout& layout) {
        int used=0;
        for(int l=0;l<40;l++) {
            const auto size=layout.blob_bytes(l);
            if(size<=0 || size%256) throw std::logic_error("row stride");
            bytes[l]=size;
            int at=used;
            for(int j=used;j>0;j--)
                if(bytes[order[j-1]]==size) { at=j; break; }
            for(int j=used;j>at;j--) order[j]=order[j-1];
            order[at]=l;
            ++used;
        }
    }
    bool first(int i) const { return i==0 || bytes[order[i]]!=bytes[order[i-1]]; }
    bool last(int i) const { return i==39 || first(i+1); }
};

// The serial server thread lends and refills the same cache. The startup
// profile remains immutable. Keep an inverse map for completed exchanges.
class SlotOwners {
    const void* cache;
    std::int64_t bytes[40]{};
    std::vector<int32_t> owners;
    inline static thread_local SlotOwners* current=nullptr;
public:
    template<class Cache, class Layout> SlotOwners(Cache& source, bool enabled, const Layout& layout):cache(&source) {
        if(!enabled) return;
        if(current || source.slots()<=0 || source.slots()>10240)
            throw std::logic_error("row slot geometry");
        for(int l=0;l<40;l++) {
            bytes[l]=layout.blob_bytes(l);
            if(bytes[l]<=0 || bytes[l]%256) throw std::logic_error("row ownership size");
        }
        owners.assign(source.slots(),-1);
        for(int i=0;i<10240;++i) {
            const auto slot=source.slot_of(i/256,i%256);
            if(slot<0) continue;
            if(size_t(slot)>=owners.size() || owners[slot]>=0 ||
               source.slot_room(slot)!=std::size_t(bytes[i/256]))
                throw std::logic_error("row startup ownership");
            owners[slot]=i;
        }
        current=this;
    }
    SlotOwners(const SlotOwners&)=delete;
    SlotOwners& operator=(const SlotOwners&)=delete;
    ~SlotOwners() { if(current==this) current=nullptr; }

    int owner(int slot) const {
        if(current!=this || slot<0 || size_t(slot)>=owners.size() || owners[slot]<0)
            throw std::logic_error("missing row slot owner");
        return owners[slot];
    }

    void publish(int slot,int key) {
        if(owners.empty()) return;
        if(current!=this || slot<0 || size_t(slot)>=owners.size() ||
           key<0 || key>=10240 || owners[slot]<0 || bytes[key/256]!=bytes[owners[slot]/256])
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
