#include "control_domains.h"
#include <iostream>

int main(){
    auto ok=vd22_fault_domains(true,true,true,true,false,false,false);
    if(!ok.legs || !ok.arm)return 1;
    auto arm=vd22_fault_domains(true,true,true,true,false,false,true);
    if(!arm.legs || arm.arm)return 2;
    auto z1stale=vd22_fault_domains(true,true,true,false,false,false,false);
    if(!z1stale.legs || z1stale.arm)return 3;
    auto b2=vd22_fault_domains(true,true,true,true,false,true,false);
    if(b2.legs || b2.arm)return 4;
    auto emergency=vd22_fault_domains(true,true,true,true,true,false,false);
    if(emergency.legs || emergency.arm)return 5;
    auto stale=vd22_fault_domains(true,false,true,true,false,false,false);
    if(stale.legs || stale.arm)return 6;
    std::cout<<"PASS: Z1-only fault preserves leg position control; B2/watchdog faults disable both\n";
}
