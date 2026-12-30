#pragma once

// Single-request diagnostic only. Each stored result belongs to one
// occurrence of one expert, on one exact FP32 input, in one frozen build.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace row_tg::exposure {
struct Tape {
    static constexpr std::size_t cols=2048*sizeof(float), width=16+2*cols;
    static constexpr std::size_t limit=269396;
    static constexpr std::size_t bytes=limit*width;
    static_assert(sizeof(float)==4 && bytes>UINT32_MAX);
    inline static thread_local Tape* active=nullptr;
    unsigned char* data=nullptr;
    std::uintptr_t base[40]{};
    std::size_t pitch[40]{},cursor=0;
    int mode=-1,windows=0,calls=0,jobs=0,read=0,written=0,verified=0;
    int parts[2][3]{},copied_calls=0,copied=0;

    Tape()=default;
    Tape(const Tape&)=delete;
    ~Tape() { if(data) ::munmap(data,bytes); }

    void open() {
        const char* value=std::getenv("STRATA_ROW_TG_EXPOSURE");
        const char* path=std::getenv("STRATA_ROW_TG_FILE");
        if(!value || *value<'0' || *value>'6' || value[1] || active || mode!=-1)
            throw std::logic_error("TG exposure mode");
        mode=*value-'0';
        if(!mode && !path) return;
        if(!mode || !path || std::strncmp(path,"/proc/",6))
            throw std::logic_error("TG exposure handle");
        const bool capture=mode==1;
        const int fd=::open(path,(capture?O_RDWR:O_RDONLY)|O_CLOEXEC);
        struct stat info{};
        const int seals=F_SEAL_SHRINK|F_SEAL_GROW|(capture?0:F_SEAL_SEAL|F_SEAL_WRITE);
        if(fd<0 || ::fstat(fd,&info) || !S_ISREG(info.st_mode) || info.st_nlink ||
           info.st_uid!=::geteuid() || (info.st_mode&0777)!=0600 || info.st_size!=bytes ||
           ::fcntl(fd,F_GET_SEALS)!=seals) {
            if(fd>=0) ::close(fd);
            throw std::runtime_error("TG exposure descriptor");
        }
        void* p=::mmap(nullptr,bytes,capture?PROT_READ|PROT_WRITE:PROT_READ,MAP_SHARED,fd,0);
        ::close(fd);
        if(p==MAP_FAILED) throw std::runtime_error("TG exposure map");
        data=static_cast<unsigned char*>(p);
        // Page tables outside request clocks. No weight or output is fetched
        // by the verifier until the exact corresponding input is checked.
        if(::madvise(data,bytes,capture?MADV_POPULATE_WRITE:MADV_POPULATE_READ))
            throw std::runtime_error("TG exposure prefault");
    }

    void layer(int l,const unsigned char* first,const unsigned char* last,std::size_t stride) {
        const auto p=reinterpret_cast<std::uintptr_t>(first);
        const auto q=reinterpret_cast<std::uintptr_t>(last);
        if(l<0 || l>=40 || !p || q<p || stride!=(l<5?1677312u:1939456u) || q-p!=255*stride)
            throw std::runtime_error("TG exposure arena");
        base[l]=p;
        pitch[l]=stride;
    }

    void finish() const {
        if(active || windows!=906 || calls!=34601 || jobs!=211375 || cursor!=limit ||
           read!=(mode>=2?int(limit):0) || written!=(mode==1?int(limit):0) ||
           verified!=(mode==2?int(limit):0))
            throw std::runtime_error("TG exposure totals");
        std::fprintf(stderr,
            "ROWEXPOSE %d %d %d %d %zu %d %d %d %d %d %d %d %d %d %d %d\n",
            mode,windows,calls,jobs,cursor,read,written,verified,copied_calls,copied,
            parts[0][0],parts[0][1],parts[0][2],parts[1][0],parts[1][1],parts[1][2]);
    }
};

struct Window {
    explicit Window(Tape& t) {
        if(Tape::active || t.windows>=906) throw std::logic_error("TG exposure window");
        ++t.windows;
        Tape::active=&t;
    }
    Window(const Window&)=delete;
    ~Window() { Tape::active=nullptr; }
};
}
