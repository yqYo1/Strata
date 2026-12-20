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
    int high,limit;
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

void simulate(Table slots,const std::vector<Visit>& visits,int metric,int streak) {
    const bool baseline=metric==0;
    std::array<float,layers*experts> usage{};
    using Ranked=std::pair<float,int>;
    struct Choice { float gain; int layer,in,out; };
    std::vector<Ranked> cold,hot;
    std::vector<Choice> choices;
    long long payload=0,transfers=0;
    int jobs=0,reads=0,misses=0,swaps=0;
    int low_run=0, changed=0;
    for(int w=0;w<int(visits.size());++w) {
        const auto& visit=visits[w];
        // Score only after consecutive completed full histories.
        const bool change_score=!baseline && low_run>=streak;
        changed+=change_score;
        low_run=w+1>=16 && !visit.high ? low_run+1 : 0;
        choices.clear();
        for(int l=0;l<layers;++l) {
            int counts[experts]{};
            for(unsigned item:visit.routes[l]) {
                const int e=item&255, key=l*experts+e;
                if(baseline && int(item>>8)!=slots[key]+1) {
                    std::fprintf(stderr,"slot mismatch %d %d %d\n",w,l,e);
                    std::abort();
                }
                int prev=counts[e]++;
                if(!change_score || metric==0 || (metric==1 ? prev==0 : prev%2==0))
                    usage[key]+=1.f;
                if(slots[key]<0) {
                    ++misses;
                    jobs+=prev==0;
                    if(prev%2==0) { ++reads; payload+=bytes(l); }
                }
            }
            if(!visit.limit) continue;
            const bool low=w+1>=16 && !visit.high;
            cold.clear();
            hot.clear();
            for(int e=0;e<experts;++e) {
                const int key=l*experts+e;
                float v=usage[key];
                usage[key]*=low ? 0.98f : 0.7f;
                if(slots[key]>=0) cold.emplace_back(v,e);
                else if(v>=2.f) hot.emplace_back(v,e);
            }
            auto n=std::min(hot.size(),cold.size());
            if(!n) continue;
            std::sort(hot.begin(),hot.end(),[](auto a,auto b){return a.first>b.first;});
            std::partial_sort(cold.begin(),cold.begin()+n,cold.end(),[](auto a,auto b){return a.first<b.first;});
            for(size_t i=0;i<n;++i) {
                if(hot[i].first<cold[i].first+1.5f) break;
                choices.push_back({hot[i].first-cold[i].first,l,hot[i].second,cold[i].second});
            }
        }
        std::sort(choices.begin(),choices.end(),[](auto a,auto b){return a.gain>b.gain;});
        const int n=std::min(visit.limit,int(choices.size()));
        if(baseline && n!=int(visit.moves.size())) {
            std::fprintf(stderr,"move count %d got %d expected %zu\n",w,n,visit.moves.size());
            std::abort();
        }
        for(int i=0;i<n;++i) {
            auto [gain,l,in,out]=choices[i];
            int key=l*experts;
            if(baseline) {
                auto m=visit.moves[i];
                if(l!=m.layer || in!=m.source || out!=m.victim || slots[key+out]!=m.slot) {
                    std::fprintf(stderr,"move %d/%d gain %g got %d %d %d expected %d %d %d\n",
                                 w,i,gain,l,in,out,m.layer,m.source,m.victim);
                    std::abort();
                }
            }
            check(slots[key+in]<0 && slots[key+out]>=0);
            std::swap(slots[key+in],slots[key+out]);
            ++swaps;
            transfers+=bytes(l);
        }
    }
    std::printf("%d %d %d %d %d %d %lld %d %lld\n",metric,streak,changed,misses,jobs,reads,payload,swaps,transfers);
}
}
int main() {
    Table initial;
    for(auto& slot:initial) slot=read_word();
    int count=read_word();
    check(count>0 && count<=4096);
    std::vector<Visit> visits(count);
    for(auto& v:visits) {
        v.high=read_word();
        v.limit=read_word();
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
    check(std::getchar()==EOF && !std::ferror(stdin));
    simulate(initial,visits,0,0);
    for(int metric:{1,2}) for(int streak:{1,4,16,32,64})
        simulate(initial,visits,metric,streak);
}
