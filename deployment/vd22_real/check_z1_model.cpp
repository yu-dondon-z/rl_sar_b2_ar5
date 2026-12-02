// Pure vendor model inspection. Does not instantiate a controller or IO.
//
// Usage: check_z1_model [q0 q1 q2 q3 q4 q5]
// With six radians supplied, checks that measured start; otherwise falls back
// to the 2026-11-21 recorded start for standalone regression.
#include "model/ArmModel.h"
#include <cstdlib>
#include <cmath>
#include <string>
#include <stdexcept>
#include <iomanip>
#include <iostream>
int main(int argc,char**argv){
    std::cout<<std::setprecision(12);
    Vec6 q;
    if(argc!=1 && argc!=7){std::cerr<<"supply zero or six joint angles\n";return 2;}
    if(argc==7){
        try{
            for(int j=0;j<6;++j){
                std::string value(argv[1+j]);size_t consumed=0;
                q[j]=std::stod(value,&consumed);
                if(consumed!=value.size() || !std::isfinite(q[j]))throw std::invalid_argument("nonfinite/trailing input");
            }
        }catch(const std::exception& e){std::cerr<<"invalid joint angle: "<<e.what()<<"\n";return 2;}
    } else {
        q<<-.0039529507,-.0995288044,-.0034691554,-.2347582281,.0281131491,-.0498838797;
    }
    for(size_t type:{36,37,38}){
        Z1Model model(type);
        std::cout<<"type="<<type<<" theta2_bias="<<model._theta2Bias<<" lower=";
        for(double v:model.getJointQMin())std::cout<<v<<",";
        std::cout<<" upper=";for(double v:model.getJointQMax())std::cout<<v<<",";
        std::cout<<" actual_start_in_range="<<model.checkAngle(q);
        Vec6 dq=Vec6::Zero(),protected_q=q;
        model.jointProtect(protected_q,dq);
        std::cout<<" protected_q="<<protected_q.transpose()
                 <<" delta="<<(protected_q-q).transpose()<<"\n";
    }
}
