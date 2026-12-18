// Original row-scaled expert diagnostic. Xe2 operand convention from our X2A tests.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <cmath>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using I = int32_t;
using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
namespace e = sycl::ext::intel::esimd;
using P = e::xmx::dpas_argument_type;
using Clock = std::chrono::steady_clock;
template<class T> using Vec = std::vector<T>;

void decode_cpu(int bits, int k, int n, const U*, const U*, const B*, const int8_t*, I*);

struct Device {
    const U *low, *high, *expanded;
    const B *meta;
    const H *scale;
    const I *a, *sums;
    const float *step;
    I *raw;
    float *out;
};

// Adjacent M tiles share one pair of weight loads and the decoded metadata.
template<int bits, bool trace, int reuse, bool packed>
void prefill_reuse(sycl::queue& q, Device d, int strips, int groups, int experts) {
    using V = e::simd<I,128>;
    using Row = e::simd<I,16>;
    q.parallel_for(sycl::nd_range<1>(experts*(4/reuse)*strips,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int id=it.get_global_linear_id(), tile=id/strips*reuse;
        int strip=tile/4*strips+id%strips;
        V acc[reuse];
#pragma unroll
        for(int i=0;i<reuse;++i) acc[i]=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t;
            auto m=e::convert<I>(e::block_load<B,16>(d.meta+w*16));
            Row gain=m>>3;
            Row b=((m&7)^4)-4;
            Row shift=bits==6 ? Row(1-4*b) : Row(-15-b);
            e::simd<U,64> low;
            e::simd<U,128> bytes;
            if constexpr(packed) low=e::block_load<U,64>(d.low+w*64);
            else bytes=e::block_load<U,128>(d.expanded+w*128);
            e::simd<U,32> high;
            if constexpr(packed && bits==6) high=e::block_load<U,32>(d.high+w*32);
#pragma unroll
            for(int i=0;i<reuse;++i) {
                int at=(tile+i)*groups+t;
                auto a=e::block_load<I,64>(d.a+at*64);
                if constexpr(packed) {
                    auto sum=e::block_load<I,8>(d.sums+at*8);
                    V dot=e::xmx::dpas<8,8,I,I,U,I,P::u4,P::s8>(V(0),low,a);
                    if constexpr(bits==6)
                        dot+=16*e::xmx::dpas<8,8,I,I,U,I,P::s2,P::s8>(V(0),high,a);
#pragma unroll
                    for(int j=0;j<8;++j) {
                        Row v=dot.template select<16,1>(16*j);
                        acc[i].template select<16,1>(16*j)+=(2*v+shift*I(sum[j]))*gain;
                    }
                } else {
                    V dot=e::xmx::dpas<8,8,I,I,U,I,P::s8,P::s8>(V(0),bytes,a);
#pragma unroll
                    for(int j=0;j<8;++j) {
                        Row v=dot.template select<16,1>(16*j);
                        acc[i].template select<16,1>(16*j)+=v*gain;
                    }
                }
            }
        }
        auto h=e::block_load<H,16>(d.scale+strip*16);
        auto unit=e::convert<float>(h.template bit_cast_view<sycl::half>().read());
#pragma unroll
        for(int i=0;i<reuse;++i) {
            int base=((tile+i)*strips+id%strips)*128;
            if constexpr(trace) e::block_store<I,128>(d.raw+base,acc[i]);
            auto step=e::block_load<float,8>(d.step+8*(tile+i));
            e::simd<float,128> y;
#pragma unroll
            for(int j=0;j<8;++j) {
                Row v=acc[i].template select<16,1>(16*j);
                y.template select<16,1>(16*j)=(e::convert<float>(v)*unit)*float(step[j]);
            }
            e::block_store<float,128>(d.out+base,y);
        }
    });
}

// Decode one token per expert, independently of prefill's M tiling.
// Each group owns 16 channels and divides K among contiguous subgroups.
template<int bits,bool packed,bool trace,int parts,int batch=1,int reuse=1>
void decode_one(sycl::queue& q,Device d,int n,int groups,int experts,int row) {
    using sycl::ext::oneapi::dot_acc;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<I,1> partial(parts*16*reuse,h);
        h.parallel_for(sycl::nd_range<1>(n*experts*parts*(batch/reuse),16*parts),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            int strip=it.get_group_linear_id(), id=it.get_local_linear_id();
            static_assert(batch%reuse==0 && 8%batch==0);
            int first=strip%(batch/reuse)*reuse;
            strip/=batch/reuse;
            int lane=id%16, part=id/16, expert=strip/(n/16);
            int r=strip*16+lane, j=expert*32+row+first;
            I acc[reuse]={};
            for(int t=part;t<groups;t+=parts) {
                int w=strip*groups+t, a=(j/8*groups+t)*8+j%8;
                int meta=d.meta[w*16+lane], gain=meta>>3;
                I dot[reuse]={};
                if constexpr(packed) {
#pragma unroll
                    for(int p=0;p<4;++p) {
                        U code=d.low[w*64+16*p+lane];
                        U even=code&0x0f0f0f0f, odd=(code>>4)&0x0f0f0f0f;
                        if constexpr(bits==6) {
                            U x=(d.high[w*32+16*(p/2)+lane]>>(16*(p%2)))&65535;
                            x^=0xaaaa;
                            x=(x|(x<<8))&0x00ff00ff;
                            x=(x|(x<<4))&0x0f0f0f0f;
                            even|=(x&0x03030303)<<4;
                            odd|=(x&0x0c0c0c0c)<<2;
                        }
#pragma unroll
                        for(int m=0;m<reuse;++m) {
                            dot[m]=dot_acc(even,d.a[(a+m)*8+2*p],dot[m]);
                            dot[m]=dot_acc(odd,d.a[(a+m)*8+2*p+1],dot[m]);
                        }
                    }
                    int b=((meta&7)^4)-4;
#pragma unroll
                    for(int m=0;m<reuse;++m)
                        dot[m]=2*dot[m]-(bits==6?63+4*b:15+b)*d.sums[a+m];
                } else {
#pragma unroll
                    for(int p=0;p<8;++p)
                        dot[0]=dot_acc(sycl::bit_cast<I>(d.expanded[w*128+16*p+lane]),d.a[a*8+p],dot[0]);
                }
#pragma unroll
                for(int m=0;m<reuse;++m) acc[m]+=dot[m]*gain;
            }
#pragma unroll
            for(int m=0;m<reuse;++m) partial[m*parts*16+id]=acc[m];
            sycl::group_barrier(it.get_group());
            if(part==0) {
#pragma unroll
                for(int m=0;m<reuse;++m) {
#pragma unroll
                    for(int p=1;p<parts;++p) acc[m]+=partial[(m*parts+p)*16+lane];
                    int out=r+(first+m)*n*experts;
                    if constexpr(trace) d.raw[out]=acc[m];
                    d.out[out]=(float(acc[m])*float(sycl::bit_cast<sycl::half>(d.scale[r])))*d.step[j+m];
                }
            }
        });
    });
}


// One, two or four routed verification rows, already in contiguous A8 layout.
// Maintain the decode row-major output even when using XMX.
template<int bits,bool trace,int rows>
void decode_xmx(sycl::queue& q,Device d,int n,int groups,int experts,int row) {
    using Row=e::simd<I,16>;
    using Tile=e::simd<I,16*rows>;
    q.parallel_for(sycl::nd_range<1>(experts*n/16,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int strip=it.get_global_linear_id(), expert=strip/(n/16);
        int j=expert*32+row;
        Tile acc=0;
        for(int t=0;t<groups;++t) {
            int w=strip*groups+t, at=(j/8*groups+t)*8+j%8;
            auto a=e::block_load<I,8*rows>(d.a+8*at);
            e::simd<I,rows> sums;
#pragma unroll
            for(int m=0;m<rows;++m) sums[m]=d.sums[at+m];
            auto m=e::convert<I>(e::block_load<B,16>(d.meta+w*16));
            Row gain=m>>3, bias=((m&7)^4)-4;
            Row correction=bits==6 ? Row(1-4*bias) : Row(-15-bias);
            auto lo=e::block_load<U,64>(d.low+64*w);
            Tile dot=e::xmx::dpas<8,rows,I,I,U,I,P::u4,P::s8>(Tile(0),lo,a);
            if constexpr(bits==6) {
                auto hi=e::block_load<U,32>(d.high+32*w);
                dot+=16*e::xmx::dpas<8,rows,I,I,U,I,P::s2,P::s8>(Tile(0),hi,a);
            }
#pragma unroll
            for(int m=0;m<rows;++m) {
                Row v=dot.template select<16,1>(16*m);
                acc.template select<16,1>(16*m)+=(2*v+correction*I(sums[m]))*gain;
            }
        }
        auto h=e::block_load<H,16>(d.scale+strip*16);
        auto unit=e::convert<float>(h.template bit_cast_view<sycl::half>().read());

#pragma unroll
        for(int m=0;m<rows;++m) {
            Row v=acc.template select<16,1>(16*m);
            int at=m*n*experts+strip*16;
            if constexpr(trace) e::block_store<I,16>(d.raw+at,v);
            e::simd<float,16> y=(e::convert<float>(v)*unit)*d.step[j+m];
            e::block_store<float,16>(d.out+at,y);
        }
    });
}

struct Arena {
    sycl::queue& q;
    Vec<void*> allocations;
    template<class T> T* upload(const Vec<T>& data,int copies) {
        auto p=sycl::malloc_device<T>(data.size()*copies,q);
        if(!p) throw std::bad_alloc();
        allocations.push_back(p);
        for(int i=0;i<copies;++i) q.memcpy(p+i*data.size(),data.data(),sizeof(T)*data.size());
        q.wait_and_throw();
        return p;
    }
    template<class T> void verify(T* p,const Vec<T>& ref,int copies) {
        Vec<T> got(ref.size()*copies);
        q.memcpy(got.data(),p,got.size()*sizeof(T)).wait_and_throw();
        for(size_t i=0;i<got.size();++i) {
            T want=ref[i%ref.size()];
            if(std::bit_cast<U>(got[i])!=std::bit_cast<U>(want)) {
                std::fprintf(stderr,"index %zu got %.12g expected %.12g\n",i,double(got[i]),double(want));
                throw std::runtime_error("device mismatch");
            }
        }
    }
    ~Arena() { q.wait(); for(auto p:allocations) sycl::free(p,q); }
};

#include "activation.hpp"
#include "packet.hpp"

template<int bits>
void test(sycl::queue& q,int k,int order,bool decode,bool prepare=false,Packet* packet=nullptr,Handoff* hand=nullptr) {
    bool replay=hand && k==512;
    const int n=1048576/k, groups=k/32, count=16;
    Vec<U> lo(n*k/8),hi(n*k/16),expanded(n*k/4);
    Vec<B> meta(n*groups);
    Vec<H> scale(n);
    Vec<float> step(32),expected(n*32);
    Vec<I> raw(n*32),a(32*k/4),straight(32*k/4),sums(32*groups);
    Vec<int8_t> plain(32*k);
    U seed=3127781;
    auto gen=[&](){ seed^=seed<<13; seed^=seed>>17; return seed^=seed<<5; };
    Vec<float> input(32*k),sign(k),rotated(32*k);
    float norm=float(1./std::sqrt(double(k)));
    if(prepare) {
        if(packet) {
            packet->read(input);
            packet->read(sign);
            if(replay) hand->activate(q,input);
        } else for(auto& v:sign) v=gen()&1?1.f:-1.f;
        for(int j=0;j<32;++j) {
            float* x=input.data()+j*k;
            if(!packet) for(int i=0;i<k;++i) {
                float value=(int(gen()%65537)-32768)*0x1p-15f;
                if(j==0) value=0;
                if(j==1) value*=1.e-34f;
                if(j==2) value=i==1?63.25f:i==0?63.75f:0.f;
                if(j==3) value=i==0?-1e4f:value;
                x[i]=value;
            }
            decode_prepare(k,x,sign.data(),norm,rotated.data()+j*k,plain.data()+j*k,&step[j]);
            Vec<float> prev(k),next(k);
            for(int i=0;i<k;++i) prev[i]=x[i]*sign[i];
            for(int mask=1;mask<k;mask*=2) {
                for(int i=0;i<k;++i)
                    next[i]=(i&mask)?prev[i^mask]-prev[i]:prev[i]+prev[i^mask];
                prev.swap(next);
            }
            float peak=0;
            for(int i=0;i<k;++i) {
                prev[i]*=norm;
                if(std::bit_cast<U>(prev[i])!=std::bit_cast<U>(rotated[j*k+i]))
                    throw std::runtime_error("rotation");
                peak=std::max(peak,std::abs(prev[i]));
            }
            float delta=peak?std::max(peak/127.f,1.e-30f):0.f;
            if(step[j]!=delta*0x1p-12f) throw std::runtime_error("scale");
            for(int i=0;i<k;++i)
                if(plain[j*k+i]!=(delta?std::nearbyint(prev[i]/delta):0))
                    throw std::runtime_error("rounding");
        }
    }
    for(int j=0;j<32;++j) {
        if(!prepare) step[j]=(1.f+(gen()%511)*0x1p-9f)*0x1p-19f;
        for(int i=0;i<k;++i) {
            int v=prepare?plain[j*k+i]:j==0?127:j==1?-127:j==2?0:int(gen()%255)-127;
            int at=(j/8*groups+i/32)*8+j%8;
            plain[j*k+i]=int8_t(v);
            int offset=decode ? i%32/8*8+(i%2)*4+(i%8)/2 : i%32;
            a[at*8+offset/4]|=std::bit_cast<I>((U(v)&255)<<(8*(offset%4)));
            straight[at*8+i%32/4]|=std::bit_cast<I>((U(v)&255)<<(8*(i%4)));
            sums[at]+=v;
        }
    }
    Vec<int16_t> codes;
    Vec<I> refRaw;
    Vec<float> refOut;
    if(packet) {
        if(replay) {
            Vec<int8_t> orig(plain.size());
            Vec<float> old(step.size());
            packet->read(orig);
            packet->read(old);
            for(size_t i=0;i<orig.size();++i) hand->changed_a+=orig[i]!=plain[i];
            for(int j=0;j<32;++j) hand->changed_step+=old[j]!=step[j];
        } else {
            packet->equal(plain,"A8");
            packet->equal(step,"step");
        }
        codes.resize(n*k);
        refRaw.resize(n*32);
        refOut.resize(n*32);
        packet->read(codes);
        packet->read(refRaw);
        packet->read(refOut);
        packet->read(lo);
        if constexpr(bits==6) packet->read(hi);
        packet->read(meta);
        packet->read(scale);
    }
    for(int r=0;r<n;++r) {
        Vec<int64_t> oracle(32);
        if(!packet) scale[r]=H(0x1400+(gen()%8192));
        for(int t=0;t<groups;++t) {
            int w=r/16*groups+t, g=r<2?31:1+gen()%31, b=r<2?-4:int(gen()%8)-4;
            if(packet) {
                B tag=meta[w*16+r%16];
                g=tag>>3;
                b=((tag&7)^4)-4;
                if(!g) throw std::runtime_error("empty gain");
            } else meta[w*16+r%16]=B((g<<3)|(b&7));
            for(int i=0;i<32;++i) {
                int u=r==0?(1<<bits)-1:r==1?0:int(gen()%(1<<bits));
                if(packet) {
                    u=(lo[w*64+i/8*16+r%16]>>(4*(i%8)))&15;
                    if constexpr(bits==6) {
                        U upper=hi[w*32+i/16*16+r%16]>>(2*(i%16));
                        u|=((upper&3)^2)<<4;
                    }
                }
                int centered=2*u-((1<<bits)-1)-(bits==6?4:1)*b;
                for(int j=0;j<32;++j) oracle[j]+=int64_t(plain[j*k+t*32+i])*g*centered;
                if(packet) {
                    if(codes[r*k+t*32+i]!=g*centered) throw std::runtime_error("strip recovery");
                } else {
                    lo[w*64+i/8*16+r%16]|=U(u&15)<<(4*(i%8));
                    if constexpr(bits==6) hi[w*32+i/16*16+r%16]|=U(((u>>4)-2)&3)<<(2*(i%16));
                }
                expanded[w*128+i/4*16+r%16]|=U(centered&255)<<(8*(i%4));
            }
        }
        for(int j=0;j<32;++j) {
            int index=(j/8*(n/16)+r/16)*128+j%8*16+r%16;
            if(oracle[j]<INT32_MIN || oracle[j]>INT32_MAX) throw std::overflow_error("oracle");
            raw[index]=I(oracle[j]);
            expected[index]=(float(oracle[j])*float(std::bit_cast<sycl::half>(scale[r])))*step[j];
            if(replay) {
                double diff=double(expected[index])-refOut[j*n+r];
                hand->err+=diff*diff;
                hand->energy+=double(refOut[j*n+r])*refOut[j*n+r];
                hand->changed_out+=std::bit_cast<U>(expected[index])!=std::bit_cast<U>(refOut[j*n+r]);
            } else if(packet && (raw[index]!=refRaw[j*n+r] ||
                std::bit_cast<U>(expected[index])!=std::bit_cast<U>(refOut[j*n+r])))
                throw std::runtime_error("packet reference projection");
        }
    }
    Vec<I> cpu(n);
    Vec<float> final(n);
    for(int j=0;j<32;++j) {
        decode_cpu(bits,k,n,lo.data(),hi.data(),meta.data(),plain.data()+j*k,cpu.data());
        decode_finish(n,cpu.data(),scale.data(),step[j],final.data());
        for(int r=0;r<n;++r) {
            int at=(j/8*(n/16)+r/16)*128+j%8*16+r%16;
            if(cpu[r]!=raw[at] || std::bit_cast<U>(final[r])!=std::bit_cast<U>(expected[at]))
                throw std::runtime_error("AVX2 mismatch");
        }
    }
    if(!prepare && decode && bits==4 && k==2048) {
        // Reproduce the original expanded control's incorrect activation layout.
        int64_t bad=0;
        for(int i=0;i<k;++i) {
            U word=expanded[(i/32)*128+(i%32)/4*16+2];
            int code=int(int8_t(word>>(8*(i%4))));
            int index=i/8*8+2*(i%4)+(i%8)/4;
            bad+=code*(meta[(i/32)*16+2]>>3)*plain[3*k+index];
        }
        if(bad!=-23988 || raw[3*16+2]!=76096) throw std::runtime_error("layout replay");
    }
    Arena mem{q};
    Device d{mem.upload(lo,count),mem.upload(hi,count),mem.upload(expanded,count),
             mem.upload(meta,count),mem.upload(scale,count),mem.upload(a,count),
             mem.upload(sums,count),mem.upload(step,count),mem.upload(Vec<I>(n*32),count),
             mem.upload(Vec<float>(n*32),count)};
    if(prepare) prepare_device(mem,d,k,count,decode,input,sign,norm,rotated);
    auto consecutive=mem.upload(straight,count);
    auto interleaved=d.a;
    if(packet && order>=0) {
        constexpr int banks=8;
        const auto low=mem.upload(lo,count*banks);
        const auto high=mem.upload(hi,count*banks);
        const auto tags=mem.upload(meta,count*banks);
        const auto units=mem.upload(scale,count*banks);
        auto compare=[&]<int rows>() {
            const int total=n*count*rows;
            auto check=[&](int start,bool trace) {
                Vec<float> y(total);
                Vec<I> dot(total);
                for(int m=0;m<rows;++m) for(int e=0;e<count;++e) for(int r=0;r<n;++r) {
                    int j=start+m, offset=(m*count+e)*n+r;
                    int i=(j/8*(n/16)+r/16)*128+j%8*16+r%16;
                    dot[offset]=raw[i];
                    y[offset]=expected[i];
                }
                if(trace) mem.verify(d.raw,dot,1);
                mem.verify(d.out,y,1);
            };
            auto bench=[&]<int reuse>(bool timing) {
                auto submit=[&]<bool trace>(int start) {
                    int first=(start/rows%banks)*count;
                    auto stream=d;
                    stream.low=low+first*lo.size();
                    stream.high=high+first*hi.size();
                    stream.meta=tags+first*meta.size();
                    stream.scale=units+first*scale.size();
                    if constexpr(reuse==4) {
                        auto contiguous=stream;
                        contiguous.a=consecutive;
                        decode_xmx<bits,trace,rows>(q,contiguous,n,groups,count,start);
                    } else decode_one<bits,true,trace,8,rows,rows>(q,stream,n,groups,count,start);
                };
                if(!timing) {
                    for(int start=0;start<32;start+=rows) {
                        q.memset(d.raw,0x80,total*4);
                        q.memset(d.out,0xff,total*4);
                        submit.template operator()<true>(start);
                        check(start,true);
                        q.memset(d.out,0xff,total*4);
                        submit.template operator()<false>(start);
                        check(start,false);
                    }
                    return;
                }
                auto start=Clock::now();
                for(int i=0;i<128;++i) submit.template operator()<false>((i*rows)%32);
                q.wait_and_throw();
                double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                if(us<1000) throw std::runtime_error("short timing");
                check(32-rows,false);
                std::printf("batch %d %d %d %d %.4f\n",rows,k,bits,reuse,us/128);
            };
            bench.template operator()<1>(false);
            bench.template operator()<4>(false);
            if(order!=2) for(int i=0;i<8;++i) {
                if((i%4==1 || i%4==2)^(order==1)) bench.template operator()<4>(true);
                else bench.template operator()<1>(true);
            }
        };
        compare.template operator()<1>();
        compare.template operator()<2>();
        compare.template operator()<4>();
        std::printf("checked %d %d %d\n",k,bits,n*32);
        return;
    }
    auto run=[&]<bool packed>(bool timing) {
        d.a=packed?interleaved:consecutive;
        if(decode) {
            Vec<I> dot(n);
            Vec<float> y(n);
            auto reference=[&](int j) {
                for(int r=0;r<n;++r) {
                    int i=(j/8*(n/16)+r/16)*128+j%8*16+r%16;
                    dot[r]=raw[i];
                    y[r]=expected[i];
                }
            };
            for(int j=timing?3:0;j<(timing?4:32);++j) {
                reference(j);
                q.memset(d.raw,0x80,n*count*4);
                q.memset(d.out,0xff,n*count*4);
                decode_one<bits,packed,true,8>(q,d,n,groups,count,j);
                mem.verify(d.raw,dot,count);
                mem.verify(d.out,y,count);
                q.memset(d.out,0xff,n*count*4);
                decode_one<bits,packed,false,8>(q,d,n,groups,count,j);
                mem.verify(d.out,y,count);
            }
            if(!timing) return;
            auto start=Clock::now();
            for(int i=0;i<256;++i) decode_one<bits,packed,false,8>(q,d,n,groups,count,i%32);
            q.wait_and_throw();
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if(us<1000) throw std::runtime_error("short timing");
            reference(31);
            mem.verify(d.out,y,count);
            std::printf("time %d %d %d %.4f\n",k,bits,int(packed),us/256);
            return;
        }
        auto launch=[&]<bool trace>() {
            if constexpr(bits==4) {
                if(k==512) return prefill_reuse<bits,trace,4,packed>(q,d,n/16,groups,count);
            }
            prefill_reuse<bits,trace,2,packed>(q,d,n/16,groups,count);
        };
        q.memset(d.raw,0x80,n*32*count*4);
        q.memset(d.out,0xff,n*32*count*4);
        launch.template operator()<true>();
        mem.verify(d.raw,raw,count);
        mem.verify(d.out,expected,count);
        q.memset(d.out,0xff,n*32*count*4);
        launch.template operator()<false>();
        mem.verify(d.out,expected,count);
        if(!timing) return;
        auto start=Clock::now();
        for(int i=0;i<256;++i) launch.template operator()<false>();
        q.wait_and_throw();
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if(us<1000) throw std::runtime_error("short timing");
        mem.verify(d.out,expected,count);
        std::printf("time %d %d %d %.4f\n",k,bits,int(packed),us/256);
    };
    for(int i=0;i<(order<0?2:8);++i) {
        bool packed=(i%4==1 || i%4==2)^(order==1);
        if(packed) run.template operator()<true>(order>=0);
        else run.template operator()<false>(order>=0);
    }
    if(hand && !replay) (hand->gate.empty()?hand->gate:hand->up)=refOut;
    std::printf("checked %d %d %d\n",k,bits,n*32);
}

int main(int argc,char** argv) try {
    if(argc!=4) return 2;
    int order=std::stoi(argv[1]);
    bool decode=std::stoi(argv[2])==1;
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list es){
        for(auto &e:es) std::rethrow_exception(e);
    },sycl::property::queue::in_order{});
    auto name=q.get_device().get_info<sycl::info::device::name>();
    if(name.find("B570")==std::string::npos || q.get_backend()!=sycl::backend::ext_oneapi_level_zero) return 3;
    std::puts(name.c_str());
    if(order<0) for(int k:{2048,512}) { test<4>(q,k,order,decode); test<6>(q,k,order,decode); }
    if(order<0) for(int k:{2048,512}) {
        test<4>(q,k,order,decode,true);
        test<6>(q,k,order,decode,true);
    }
    Packet packet(argv[3]);
    for(int layer:{0,5}) {
        test<4>(q,2048,order,decode,true,&packet);
        test<4>(q,2048,order,decode,true,&packet);
        if(layer==0) test<4>(q,512,order,decode,true,&packet);
        else test<6>(q,512,order,decode,true,&packet);
    }
    packet.end();
    if(order>=0) { std::puts("PASS"); return 0; }
    Packet chain(argv[3]);
    for(int layer:{0,5}) {
        Handoff hand;
        test<4>(q,2048,-1,decode,true,&chain,&hand);
        test<4>(q,2048,-1,decode,true,&chain,&hand);
        if(layer==0) test<4>(q,512,-1,decode,true,&chain,&hand);
        else test<6>(q,512,-1,decode,true,&chain,&hand);
        hand.report();
    }
    chain.end();
    std::puts("PASS");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
