#pragma once

// Private chronological replay, one host caller and five pool workers.
// Generated host switches are local to this translation unit pair.
namespace row_engine {
struct TgWave {
    int mode=0;
    bool poison=false;
    unsigned split[3]{}, whole=0, paired=0, extra=0, partial[3]{}, joined=0;
};
struct TgWaveScope {
    explicit TgWaveScope(TgWave&);
    ~TgWaveScope();
    TgWaveScope(const TgWaveScope&)=delete;
    TgWaveScope& operator=(const TgWaveScope&)=delete;
};
}
