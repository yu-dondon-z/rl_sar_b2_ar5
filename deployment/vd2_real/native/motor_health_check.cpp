#include "motor_health.h"
#include <iostream>
int main(){
    unsigned lost[12]={0,0,5};MotorHealth h;
    for(int i=0;i<=310;++i)h.update(i*.01,i*10,lost,true);
    if(!h.valid(3.1) || h.baseline[2]!=5 || !h.freeze(3.1))return 1;
    lost[2]=6;h.update(3.11,3110,lost,true);
    if(!h.latched || h.ready)return 2;
    lost[2]=5;h.update(3.12,3120,lost,true);
    if(!h.latched)return 3;
    MotorHealth startup;
    for(int i=0;i<200;++i)startup.update(i*.01,i*10,lost,true);
    lost[2]=0;startup.update(2.,2000,lost,true);
    if(startup.ready || startup.latched)return 4;
    for(int i=201;i<=501;++i)startup.update(i*.01,i*10,lost,true);
    if(!startup.freeze(5.01))return 5;
    startup.update(5.02,5020,lost,false);
    if(!startup.latched)return 6;
    MotorHealth gap;
    for(int i=0;i<=310;++i)gap.update(i*.01,i*10,lost,true);
    if(!gap.freeze(3.1) || gap.valid(3.2))return 7;
    gap.update(3.2,3200,lost,true);
    if(!gap.latched)return 8;
    std::cout<<"PASS: stable nonzero lost, baseline change latch, bad health and stale rejection\n";
}
