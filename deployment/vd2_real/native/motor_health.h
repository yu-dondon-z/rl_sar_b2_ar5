#pragma once
#include <array>
#include <cmath>
#include <cstdint>

// Experimental 400..800 Hz bounds inherited from the reviewed VA15 guard.
// Raw lost values are not reinterpreted as a documented cumulative counter.
struct MotorHealth {
    std::array<unsigned,12> baseline{};
    double since=-1, last=-1;
    uint32_t tick=0;
    bool ready=false, frozen=false, latched=false;
    void update(double now,uint32_t next_tick,const unsigned* lost,bool healthy){
        if(latched)return;
        if(!std::isfinite(now) || (last>=0 && now<last)){reject();return;}
        if(last>=0 && next_tick==tick)return;
        bool contiguous=last<0 || (now-last<=.05 &&
            uint32_t(next_tick-tick)>0 && uint32_t(next_tick-tick)<=50);
        last=now;tick=next_tick;
        bool same=true;
        for(int i=0;i<12;++i)if(lost[i]!=baseline[i])same=false;
        if(!healthy || !contiguous){reject();return;}
        if(since<0 || !same){
            if(frozen){reject();return;}
            for(int i=0;i<12;++i)baseline[i]=lost[i];
            since=now;ready=false;
        }
        ready=now-since>=3.;
    }
    void reject(){ready=false;since=-1;if(frozen)latched=true;}
    bool valid(double now)const{return ready && !latched && last>=0 && now>=last && now-last<=.05;}
    bool freeze(double now){if(!valid(now))return false;frozen=true;return true;}
};
