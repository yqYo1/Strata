#pragma once
#include <cstdio>
#include <cstdlib>

namespace row_engine {
// Decode only. Use accepted drafts per verification as well as acceptance
// fraction so that short, accurate drafts do not imply high reuse.
struct WindowPolicy {
    const char* setting = std::getenv("STRATA_ROW_POLICY");
    const bool trace = std::getenv("STRATA_QWEN4_DECODE_ROUTES") != nullptr;
    int windows = 0, accepted = 0, offered = 0, wide = 0, batches = 0;

    int decide(int hits, int proposals, bool eligible) {
        if (!setting || setting[0] < '1' || setting[0] > '3' || setting[1] ||
            !eligible || hits < 0 || hits > proposals || proposals > 7)
            std::abort();
        const int mask = setting[0] - '0';
        ++windows;
        accepted += hits;
        offered += proposals;
        const bool high = windows >= 8 && accepted >= 4 * windows && 20 * accepted >= 17 * offered;
        wide += high;
        const int interval = high && (mask & 1) ? 1 : 4;
        const int limit = windows % interval ? 0 : high && (mask & 2) ? 96 : 16;
        batches += limit != 0;
        if (trace) std::fprintf(stderr,"ROWSTEP %d %d %d %d\n",windows,hits,proposals,limit);
        return limit;
    }

    void report() const {
        if (setting) std::fprintf(stderr,"ROWPOLICY %s %d %d %d %d %d\n",
                                  setting,windows,accepted,offered,wide,batches);
    }
};
}

namespace row_engine {
// Request-local DFlash2 decode experiment. Track each prediction until
// the target emits a mismatch, even if verification stopped earlier.
struct DecodeCalibration {
    struct Pending {
        int ids[7], bins[7], next;
    };
    struct Counts { int seen=0, hit=0; };
    Pending pending[7]{};
    Counts history[7][10]{};
    int count=0, windows=0, changed=0, extra=0, saved=0, labels=0;
    const bool enabled=std::getenv("STRATA_ROW_CALIBRATE")!=nullptr;
    const bool audit=std::getenv("STRATA_ROW_CALIBRATION_CHECK")!=nullptr;

    int width(const int* ids,const float* p,int base,int cap,int pos) {
        if (cap!=8 || count>=7 || base<1 || base>8) std::abort();
        auto& q=pending[count++];
        q.next=0;
        int result=1;
        double chain=1;
        for (int j=0;j<7;++j) {
            if (!(p[j]>=0 && p[j]<=1) || ids[j]<0) std::abort();
            const double confidence=p[j];
            const int bin=confidence==1 ? 9 : int(confidence*10);
            q.ids[j]=ids[j];
            q.bins[j]=bin;
            const auto& h=history[j][bin];
            // Shrink empirical conditional accuracy toward this draft's
            // original probability with twelve equivalent observations.
            chain*=(12*confidence+h.hit)/(12+h.seen);
            if (chain>=0.4) ++result;
        }
        ++windows;
        changed+=result!=base;
        if (result>base) extra+=result-base;
        else saved+=base-result;
        if (audit) {
            std::fprintf(stderr,"ROWCAL %d %d %d",pos,base,result);
            for (int j=0;j<7;++j) std::fprintf(stderr," %d %a",ids[j],double(p[j]));
            std::fprintf(stderr,"\n");
        }
        return result;
    }

    void observe(int token) {
        int keep=0;
        for (int i=0;i<count;++i) {
            auto& q=pending[i];
            int j=q.next++;
            auto& h=history[j][q.bins[j]];
            ++h.seen;
            ++labels;
            if (token==q.ids[j]) {
                ++h.hit;
                if (q.next<7) pending[keep++]=q;
            }
        }
        count=keep;
    }

    void report() const {
        if (enabled) std::fprintf(stderr,"ROWCALRESULT %d %d %d %d %d\n",
                                  windows,changed,extra,saved,labels);
    }
};
}
