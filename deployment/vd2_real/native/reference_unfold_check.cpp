#include "reference_unfold.h"
#include <iostream>
int main(){
    ReferenceUnfold drive;ReferenceUnfold::Six q={0,.1,-.1,0,0,0},lo={-3,0,-3,-2,-2,-3},hi={3,3,0,2,2,3};
    drive.capture(q,0.);
    auto desired=q;desired[2]=-1.5;
    for(int k=0;k<=2600;++k){
        auto prev=drive.reference;drive.step(desired,q,lo,hi,k*.002);
        for(int j=0;j<6;++j)if(std::abs(drive.reference[j]-prev[j])>.001600001)return 1;
        if(drive.kp[2]>15.000001 || drive.kw[2]>1000.000001)return 2;
    }
    if(std::abs(drive.reference[2]-(-.25))>1e-9 || drive.kp[2]!=15. || drive.kw[2]!=1000.)return 3;
    // The source clamps a lagging target, rather than stopping trajectory on lag.
    q[2]=-.2;drive.step(desired,q,lo,hi,5.202);
    if(drive.reference[2]>=-.25)return 4;
    // Active 500 Hz torque ceiling: negative j3 overload (-26.5 Nm) backs off (+), positive j2 (+48 Nm) backs off (-).
    double before_j3=drive.reference[2],before_j2=drive.reference[1];
    ReferenceUnfold::Six over_tau={0.,48.,-26.5,0.,0.,0.};
    desired[1]=1.5;desired[2]=-1.5;
    drive.step(desired,q,over_tau,lo,hi,5.204);
    if(drive.reference[2]<=before_j3 || drive.reference[2]-before_j3>.001600001)return 6;
    if(drive.reference[1]>=before_j2 || before_j2-drive.reference[1]>.001600001)return 7;
    try{drive.step(desired,q,lo,hi,6.);return 5;}catch(const std::runtime_error&){}
    std::cout<<"PASS: V12 half gains, five-second join, measured error clamp, 500 Hz torque ceiling and 0.8 reference slew; no IO\n";
}
