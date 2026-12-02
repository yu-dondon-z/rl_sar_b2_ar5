#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

// Port of b2_z1_v12_turn_follow_20261123 SDK_POSITION branch ONLY.
// SDK KP/KW units, not physical torque PD. No gravity feedforward or 33Nm claim.
struct ReferenceUnfold {
    using Six=std::array<double,6>;
    Six entry{},reference{},kp{},kw{};
    double started=0,last=0;
    bool captured=false;
    void capture(const Six& q,double now){entry=reference=q;started=last=now;captured=true;}
    void step(const Six& desired,const Six& measured,const Six& lower,const Six& upper,double now){
        step(desired,measured,Six{0,0,0,0,0,0},lower,upper,now);
    }
    void step(const Six& desired,const Six& measured,const Six& measured_tau,
              const Six& lower,const Six& upper,double now){
        if(!captured || now<last || now-last>.05)throw std::runtime_error("reference unfold timing gap");
        const double dt=now-last,p=std::clamp((now-started)/5.,0.,1.);
        const Six base_kp={20,30,30,20,15,10},error={.32,.32,.15,.186,.133,.2};
        // Per-joint soft torque ceiling with thermal headroom below Z1 27.4 Nm single-motor alarm
        // (j2 is dual-motor 66 Nm; j3 held 28.5-28.9 Nm triggered Motor 3 windings overheat 0x04).
        const Six tau_cap={23.,46.,22.,20.,20.,20.},kp_phys={100.,150.,150.,100.,75.,50.};
        for(int i=0;i<6;++i){
            if(!std::isfinite(desired[i]) || !std::isfinite(measured[i]))throw std::runtime_error("nonfinite reference unfold");
            kp[i]=base_kp[i]*.5*p;kw[i]=10.+p*(1000.-10.);
            const double env_lo=std::min(lower[i],entry[i]),env_hi=std::max(upper[i],entry[i]);
            const double lo=std::max(env_lo,measured[i]-error[i]);
            const double hi=std::min(env_hi,measured[i]+error[i]);
            const double target=lo>hi?measured[i]:std::clamp(entry[i]+p*(desired[i]-entry[i]),lo,hi);
            double next=reference[i]+std::clamp(target-reference[i],-.8*dt,.8*dt);
            if(std::isfinite(measured_tau[i]) && std::abs(measured_tau[i])>tau_cap[i]){
                const double excess=std::abs(measured_tau[i])-tau_cap[i];
                const double backoff=std::min(.8*dt,.5*excess/kp_phys[i]);
                if(measured_tau[i]>0.) next=std::min(next,reference[i]-backoff);
                else next=std::max(next,reference[i]+backoff);
                next=std::clamp(next,env_lo,env_hi);
            }
            reference[i]=next;
        }
        last=now;
    }
};
