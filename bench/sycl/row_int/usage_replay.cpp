// Offline serial decode placement model. Compare every control decision
// against live G25 before interpreting alternative usage and admission rules.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {
constexpr int layers=40, experts=256;
using Table=std::array<int32_t,layers*experts>;
struct Move { int layer, source, victim, slot; };
struct Visit {
    int high,limit,keep;
    std::array<std::vector<unsigned>,layers> routes;
    std::vector<Move> moves;
};
int read_word() {
    int32_t v;
    if(std::fread(&v,sizeof v,1,stdin)!=1) std::abort();
    return v;
}
void check(bool ok) { if(!ok) std::abort(); }
int bytes(int l) { return l<5 ? 1677312 : 1939456; }

using Scores=std::array<float,layers*experts>;
void simulate(Table slots,const std::vector<Visit>& visits,int span,Scores usage,bool mixed,int mode=0) {
    using Ranked=std::pair<float,int>;
    struct Choice { float gain; int in,out; };
    std::vector<Ranked> cold,hot;
    std::vector<Choice> choices;
    long long payload=0,transfers=0;
    int jobs=0,reads=0,misses=0,swaps=0;
    int cross=0,split=0,whole=0;
    long long rounds=0,peak_sum=0;
    std::array<long long,layers> volume{};
    for(int w=0;w<int(visits.size());++w) {
        const auto& visit=visits[w];
        const bool low=w+1>=16 && !visit.high;
        const int width=span;
        int last=0;
        long long peak=0;
        choices.clear();
        for(int l=0;l<layers;++l) {
            int counts[experts]{};
            const auto before=payload;
            const int start_jobs=jobs;
            const auto& route=visit.routes[l];
            const int rows=int(route.size())/8;
            const int rejected=rows-visit.keep;
            check(rejected>=0 && visit.keep>=1);
            for(unsigned item:route) {
                const int e=item&255, key=l*experts+e;
                if(!mode && int(item>>8)!=slots[key]+1) {
                    std::fprintf(stderr,"slot mismatch %d %d %d\n",w,l,e);
                    std::abort();
                }
                int prev=counts[e]++;
                usage[key]+=1.f;
                if(slots[key]<0) {
                    ++misses;
                    jobs+=prev==0;
                    if(prev%2==0) { ++reads; payload+=bytes(l); }
                }
            }
            // A serial verifier learns the prefix only after all rows
            // have counted. Correct in a second pass, in original order.
            if(mode && low && rejected>0) {
                const int family=mode/100;
                const float change=(mode%100-16)/16.f;
                for(int t=0;t<rows;++t) {
                    float delta=0.f;
                    if(family==1 && t>=visit.keep) delta=change;
                    if(family==2 && t>visit.keep) delta=change;
                    if(family==3 && t==visit.keep) delta=change;
                    if(family==4) delta=change*(t>=visit.keep ? visit.keep : -rejected)/rows;
                    if(delta!=0.f)
                        for(int i=8*t;i<8*t+8;++i)
                            usage[l*experts+(route[i]&255)]+=delta;
                }
            }
            const int work=jobs-start_jobs;
            split+=work>=1 && work<=3;
            whole+=work>=4;
            rounds+=(work+5)/6;
            peak=std::max(peak,payload-before);
            volume[l]+=payload-before;
            if(!visit.limit) continue;
            // Never mix early 1677312-byte and later 1939456-byte slots.
            if(l==last) {
                cold.clear();
                hot.clear();
                last=std::min(l+width,l<5 ? 5 : layers);
            }
            for(int e=0;e<experts;++e) {
                const int key=l*experts+e;
                float v=usage[key];
                usage[key]*=low ? 0.98f : 0.7f;
                if(slots[key]>=0) cold.emplace_back(v,key);
                else if(v>=2.f) hot.emplace_back(v,key);
            }
            if(l+1!=last) continue;
            auto n=std::min(hot.size(),cold.size());
            if(!n) continue;
            std::sort(hot.begin(),hot.end(),[](auto a,auto b){return a.first>b.first;});
            std::partial_sort(cold.begin(),cold.begin()+n,cold.end(),[](auto a,auto b){return a.first<b.first;});
            for(size_t i=0;i<n;++i) {
                if(hot[i].first<cold[i].first+1.5f) break;
                choices.push_back({hot[i].first-cold[i].first,hot[i].second,cold[i].second});
            }
        }
        peak_sum+=peak;
        std::sort(choices.begin(),choices.end(),[](auto a,auto b){return a.gain>b.gain;});
        const int n=std::min(visit.limit,int(choices.size()));
        if(!mode && n!=int(visit.moves.size())) {
            std::fprintf(stderr,"move count %d got %d expected %zu\n",w,n,visit.moves.size());
            std::abort();
        }
        for(int i=0;i<n;++i) {
            auto [gain,in,out]=choices[i];
            const int l=in/experts;
            check(bytes(l)==bytes(out/experts));
            cross+=l!=out/experts;
            if(!mode) {
                auto m=visit.moves[i];
                if(l!=m.layer || in%experts!=m.source || out!=m.victim || slots[out]!=m.slot) {
                    std::fprintf(stderr,"move %d/%d gain %g got %d %d %d expected %d %d %d\n",
                                 w,i,gain,l,in,out,m.layer,m.source,m.victim);
                    std::abort();
                }
            }
            check(slots[in]<0 && slots[out]>=0);
            std::swap(slots[in],slots[out]);
            ++swaps;
            transfers+=bytes(l);
        }
    }
    std::printf("%d %d %d %d %d %lld %d %lld %d %d %d %lld %lld %lld\n",
                span,mode,misses,jobs,reads,payload,swaps,transfers,cross,split,whole,
                rounds,peak_sum,*std::max_element(volume.begin(),volume.end()));
    if(mixed) {
        check(std::fwrite(slots.data(),sizeof(int32_t),slots.size(),stdout)==slots.size());
        check(std::fwrite(usage.data(),sizeof(float),usage.size(),stdout)==usage.size());
    }
}
}
int main() {
    int span=read_word();
    check(span==1 || span==35);
    Table initial;
    for(auto& slot:initial) slot=read_word();
    int count=read_word();
    check(count>0 && count<=4096);
    std::vector<Visit> visits(count);
    for(auto& v:visits) {
        v.high=read_word();
        v.limit=read_word();
        v.keep=read_word();
        int moves=read_word();
        check(moves>=0 && moves<=v.limit && v.limit<=96);
        for(int i=0;i<moves;++i) v.moves.push_back({read_word(),read_word(),read_word(),read_word()});
        int layer=0;
        for(auto& route:v.routes) {
            int header=read_word(),n=header%256;
            check(header/256==layer++ && n>=8 && n<=64 && n%8==0);
            for(int i=0;i<n;++i) route.push_back(read_word());
        }
    }
    Scores previous{};
    const bool mixed=std::getenv("STRATA_ROW_MIXED_AUDIT")!=nullptr;
    if(mixed) check(std::fread(previous.data(),sizeof(float),previous.size(),stdin)==previous.size());
    simulate(initial,visits,span,previous,mixed);
    if(mixed && span==35 && std::getenv("STRATA_ROW_PREFIX_WEIGHT")) {
        auto owners=[](Table slots) {
            for(auto& id:slots) if(id<0) id=-1;
            for(int first:{0,5*experts})
                std::sort(slots.begin()+first,first ? slots.end() : slots.begin()+5*experts);
            return slots;
        };
        const auto baseline=owners(initial);
        for(int family:{1,2,3,4}) for(int weight:{0,4,8,12,14,15,17,18,20,24,28,32}) {
            const int mode=100*family+weight;
            Table prior;
            for(auto& slot:prior) slot=read_word();
            check(owners(prior)==baseline);
            Scores scores;
            check(std::fread(scores.data(),sizeof(float),scores.size(),stdin)==scores.size());
            simulate(prior,visits,span,scores,true,mode);
        }
    }
    check(std::getchar()==EOF && !std::ferror(stdin));
}
