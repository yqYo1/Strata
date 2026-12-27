// Offline bounds on bytes read by the host for a fixed TG routing trace.
// A cache hit always avoids the same logical traversals under this model.
// No timing weights, and no inference calls.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Count = std::int64_t;
constexpr Count unreachable = -((Count)1 << 54);
constexpr int slots_per_layer = 256;
constexpr int total = 40 * slots_per_layer;

void require(bool b) {
    if (!b) throw std::runtime_error("invalid cache replay");
}
int word() {
    int32_t x{};
    require(std::fread(&x,sizeof(x),1,stdin)==1);
    return x;
}
struct Epoch {
    int budget;                 // inbound changes at start of this epoch
    std::vector<Count> reward;   // host bytes avoided
};

struct Demand {
    std::vector<int> kind, owners, available;
    std::vector<Epoch> history;
    Count control{}, ceiling{};
    int groups() const { return int(available.size()); }
    int keys() const { return int(kind.size()); }
    int periods() const { return int(history.size()); }
};

struct Rate {
    Count cost=0;   // bytes per admission
    std::vector<Count> rent;
};
using Prices = std::vector<Rate>;

Prices zero(const Demand& d) {
    return Prices(d.periods(), Rate{0, std::vector<Count>(d.groups())});
}

// Lagrangian relaxation. For each nonnegative admission price and slot
// price, every feasible placement path gives a lower or equal reward.
// Maximize the adjusted reward independently for each expert. Count
// supply violations on one maximizer, including on exact ties.
Count estimate(const Demand& d, const Prices& p, Prices& gradient) {
    const auto& period=d.history;
    gradient=zero(d);
    int n=d.periods(), k=d.keys();
    Count result=0;
    std::vector<Count> hot(k),cold(k);
    std::vector<unsigned char> pred(size_t(n)*k);
    for (int i=0;i<k;++i) {
        hot[i]=d.owners[i] ? period[0].reward[i] : unreachable;
        cold[i]=d.owners[i] ? unreachable : 0;
    }
    for (int t=1;t<n;++t) {
        auto& g=gradient[t];
        const auto& price=p[t];
        require(price.cost>=0);
        result+=price.cost*period[t].budget;
        g.cost=period[t].budget;
        for (int j=0;j<d.groups();++j) {
            result+=price.rent[j]*d.available[j];
            g.rent[j]=d.available[j];
        }
        for (int i=0;i<k;++i) {
            Count in=hot[i], out=cold[i];
            // Bits are the selected predecessor for a cold (0) or hot (1) end.
            pred[size_t(t)*k+i]=(in>out) | (int(in>=out-price.cost)<<1);
            cold[i]=std::max(in,out);
            hot[i]=std::max(in,out-price.cost)+period[t].reward[i]-price.rent[d.kind[i]];
        }
    }
    std::vector<unsigned char> chosen(k);
    for(int i=0;i<k;++i) {
        result+=std::max(cold[i],hot[i]);
        chosen[i]=hot[i]>cold[i];
    }
    for(int t=n-1;t>0;--t) {
        for (int i=0;i<k;++i) {
            const int state=chosen[i];
            const int prev=(pred[size_t(t)*k+i]>>state)&1;
            gradient[t].rent[d.kind[i]]-=state;
            gradient[t].cost-=state && !prev;
            chosen[i]=prev;
        }
    }
    for(int i=0;i<k;++i) require(chosen[i]==d.owners[i]);
    require(result>=d.control);
    return result;
}

Count capacity(const Demand& d) {
    Count ret=0;
    std::vector<Count> group;
    for (int i=0;i<d.keys();++i) ret+=d.owners[i]*d.history.front().reward[i];
    for (int t=1;t<d.periods();++t) {
        for (int j=0;j<d.groups();++j) {
            group.clear();
            for (int i=0;i<d.keys();++i) if(d.kind[i]==j) group.push_back(d.history[t].reward[i]);
            std::sort(group.begin(),group.end(),std::greater<Count>());
            for (int i=0;i<d.available[j];++i) ret+=group[i];
        }
    }
    return ret;
}

Count bound(const Demand& d,int rounds,Count unit,bool report) {
    auto rate=zero(d),g=zero(d);
    Count best=capacity(d);
    require(best>=d.control);
    if(report) std::printf("capacity %lld\n",(long long)best);
    auto adjust=[&](Count& x,Count grad,int i) {
        // Projected, clipped subgradient. Only the dual evaluation certifies
        // the bound. The schedule need not converge and may end with a gap.
        const Count step=(unit*2)>>(i/12);
        const Count move=std::clamp(grad*step/256,-step,step);
        x=std::clamp(x-move,Count(0),unit*128);
    };
    for (int i=0;i<rounds;++i) {
        Count value=estimate(d,rate,g);
        best=std::min(best,value);
        if(report && ((i+1)%12==0 || !i))
            std::printf("dual %d %lld %lld\n",i+1,(long long)value,(long long)best);
        for (int t=1;t<d.periods();++t) {
            adjust(rate[t].cost,g[t].cost,i);
            for (int j=0;j<d.groups();++j) adjust(rate[t].rent[j],g[t].rent[j],i);
        }
    }
    return best;
}

// Tiny independent optimum by cache contents and exact transition budget.
Count solve(const Demand& d) {
    const unsigned size=1u<<d.keys();
    unsigned first=0;
    for (int i=0;i<d.keys();++i) first|=unsigned(d.owners[i])<<i;
    std::vector<Count> dp(size,unreachable);
    dp[first]=0;
    for(auto& period:d.history) {
        std::vector<Count> next(size,unreachable);
        for(unsigned mask=0;mask<size;++mask) {
            auto left=d.available;
            Count value=0;
            for (int i=0;i<d.keys();++i) if ((mask>>i)&1u) {
                --left[d.kind[i]];
                value+=period.reward[i];
            }
            if (std::any_of(left.begin(),left.end(),[](int count){return count!=0;})) continue;
            for (unsigned last=0;last<size;++last) {
                if(dp[last]!=unreachable && std::popcount(mask&~last)<=period.budget)
                    next[mask]=std::max(next[mask],dp[last]+value);
            }
        }
        dp.swap(next);
    }
    return *std::max_element(dp.begin(),dp.end());
}

// Fixed initial cache, one causal predictor and a feasible preview. None
// changes a live routing decision. A preview sees exactly one epoch ahead,
// so even that policy need not attain the optimum over the whole sequence.
enum class Forecast { fixed, last, smoothed, preview };

struct Cost {
    Count saved=0, bytes=0;
    int moves=0;
};

Cost simulate(const Demand& d, Forecast policy, const std::array<Count,2>& sizes) {
    require(d.groups()==2 && d.history[0].budget==0);
    auto cache=d.owners;
    std::vector<Count> score(d.keys());
    struct Move { Count gain; int in,out; };
    std::vector<Move> plan;
    Cost cost;
    for (int t=0;t<d.periods();++t) {
        const auto& period=d.history[t];
        if(t && policy!=Forecast::fixed && period.budget) {
            if(policy==Forecast::preview) score=period.reward;
            plan.clear();
            for (int g=0;g<d.groups();++g) {
                std::vector<int> hot,cold;
                for (int i=0;i<d.keys();++i)
                    if(d.kind[i]==g) (cache[i]?cold:hot).push_back(i);
                const int n=std::min<int>(period.budget,std::min(cold.size(),hot.size()));
                auto high=[&](int a,int b) { return score[a]!=score[b]?score[a]>score[b]:a<b; };
                auto low=[&](int a,int b) { return score[a]!=score[b]?score[a]<score[b]:a<b; };
                std::partial_sort(hot.begin(),hot.begin()+n,hot.end(),high);
                std::partial_sort(cold.begin(),cold.begin()+n,cold.end(),low);
                for (int m=0;m<n;++m) {
                    const Count gain=score[hot[m]]-score[cold[m]];
                    if (gain<=0) break;
                    plan.push_back({gain,hot[m],cold[m]});
                }
            }
            std::sort(plan.begin(),plan.end(),[](Move a,Move b) {
                return a.gain!=b.gain?a.gain>b.gain:a.in<b.in;
            });
            for (int m=0;m<period.budget && m<int(plan.size());++m) {
                auto [gain,in,out]=plan[m];
                require(gain>0 && !cache[in] && cache[out] && d.kind[in]==d.kind[out]);
                cache[in]=1;
                cache[out]=0;
                cost.bytes+=sizes[d.kind[in]];
                ++cost.moves;
            }
        }
        auto left=d.available;
        for(int i=0;i<d.keys();++i) {
            require(cache[i]==0 || cache[i]==1);
            left[d.kind[i]]-=cache[i];
            cost.saved+=cache[i]*period.reward[i];
            // Causal updates happen only after counting this epoch.
            if(policy==Forecast::last) score[i]=period.reward[i];
            if(policy==Forecast::smoothed) score[i]=period.reward[i]+(score[i]*7)/8;
        }
        require(std::all_of(left.begin(),left.end(),[](int x){return !x;}));
    }
    return cost;
}

void feasible(const Demand& d, Count maximum, std::array<Count,2> sizes, bool report) {
    for(auto policy:{Forecast::fixed,Forecast::last,Forecast::smoothed,Forecast::preview}) {
        auto s=simulate(d,policy,sizes);
        require(s.saved>=0 && s.saved<=maximum && s.moves>=0 && s.bytes>=0);
        if(report) std::printf("feasible %d %lld %d %lld\n",int(policy),
                    (long long)s.saved,s.moves,(long long)s.bytes);
    }
}

void verify() {
    int exact=0, tightened=0;
    for (int example=0;example<128;++example) {
        Demand d;
        d.available={1,2};
        d.kind={0,0,0,1,1,1};
        d.owners={0,1,0,1,1,0};
        unsigned rng=example;
        for (int t=0;t<5;++t) {
            Epoch part{t && example%8 ? (t+example)%4 : 0,{}};
            for (int i=0;i<6;++i) {
                rng=rng*1664525u+1013904223u;
                part.reward.push_back(example==0 ? 0 : Count((rng>>28)*(i>=3?50:40)));
                d.control+=d.owners[i]*part.reward.back();
            }
            d.history.push_back(std::move(part));
        }
        Count oracle=solve(d),loose=capacity(d);
        require(d.control<=oracle && oracle<=loose);
        feasible(d,oracle,{40,50},false);
        d.control=oracle;  // check all intermediate prices against the optimum
        const Count upper=bound(d,96,512,false);
        exact+=upper==oracle;
        tightened+=upper<loose;
        require(upper>=oracle && upper<=loose);
    }
    require(exact>0 && tightened>0);
    std::printf("exhaustive 128 %d %d\n",exact,tightened);
}

Demand read_trace() {
    Demand d;
    d.available={0,0};
    std::array<int,total> location;
    for (int i=0;i<total;++i) {
        int resident=word();
        require(resident==0 || resident==1);
        location[i]=resident;
        d.owners.push_back(resident);
        const int group=i>=5*slots_per_layer;
        d.kind.push_back(group);
        d.available[group]+=resident;
    }
    require(d.available[0]+d.available[1]==2018);
    const int windows=word();
    require(windows>1 && windows<=4096);
    int hits=0,miss=0,jobs=0,passes=0,moves=0,observed=0;
    Count swap_bytes=0;
    int inbound=0;
    for(int t=0;t<windows;++t) {
        if(t==0 || inbound!=0)
            d.history.push_back({inbound,std::vector<Count>(total)});
        auto& reward=d.history.back().reward;
        const int width=word(), accepted=word(), limit=word();
        require(width>=1 && width<=8 && accepted>=0 && accepted<width);
        require(limit==0 || limit==16 || limit==96);
        for(int l=0;l<40;++l) {
            std::array<int,256> counts{};
            const int bytes=l<5?1677312:1939456;
            for(int j=0;j<8*width;++j) {
                const int packed=word(), id=packed&255,key=256*l+id;
                require(packed>=0 && packed<512 && location[key]==(packed>>8));
                int prev=counts[id]++;
                bool cached=location[key];
                hits+=cached;
                miss+=!cached;
                jobs+=!cached && prev==0;
                if(prev%2==0) {
                    passes+=!cached;
                    reward[key]+=bytes;
                    d.ceiling+=bytes;
                    if(cached) d.control+=bytes;
                }
            }
        }
        const int changes=word();
        require(changes>=0 && changes<=limit);
        moves+=changes;
        inbound=limit;
        for(int j=0;j<changes;++j) {
            const int up=word(),down=word();
            require(up>=0 && up<total && down>=0 && down<total);
            require(!location[up] && location[down] && d.kind[up]==d.kind[down]);
            if(t+1<windows) {
                ++observed;
                swap_bytes+=d.kind[up]?1939456:1677312;
            }
            std::swap(location[up],location[down]);
        }
    }
    require(std::getchar()==EOF && !std::ferror(stdin));
    std::printf("observed %d %d %d %d %d %d %d %d %lld\n",
       windows,d.periods(),hits,miss,jobs,passes,moves,observed,(long long)swap_bytes);
    return d;
}
} // namespace

int main(int argc,char**) {
    try {
        verify();
        if(argc==1) return 0;
        require(argc==2);
        const auto d=read_trace();
        auto upper=bound(d,96,1939456,true);
        require(upper>=d.control && upper<=d.ceiling);
        feasible(d,upper,{1677312,1939456},true);
        std::printf("all live saved floor opportunity %lld %lld %lld %lld %lld\n",
                    (long long)d.ceiling,(long long)(d.ceiling-d.control),
                    (long long)d.control,(long long)(d.ceiling-upper),(long long)(upper-d.control));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
}
