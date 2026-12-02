// Offline manufacturer dynamics only. No CtrlComponents, SDK or robot IO.
#include "model/ArmModel.h"
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <cmath>
int main(int argc,char** argv){
    try{
        std::cout<<std::setprecision(12);
        Vec6 q; q<<0,1.5,-1.5,.55,0,0;
        const Vec6 zero=Vec6::Zero();
        if(argc==7){
            for(int i=0;i<6;++i){
                std::string s(argv[i+1]);size_t used=0;q[i]=std::stod(s,&used);
                if(used!=s.size() || !std::isfinite(q[i]))throw std::runtime_error("invalid angle");
            }
            for(size_t type:{36,37,38}){
                Z1Model model(type);model.addLoad(2.93);
                std::cout<<"robot_io=false type="<<type<<" load=2.93 q="<<q.transpose()
                         <<" gravity="<<model.inverseDynamics(q,zero,zero,zero).transpose()<<'\n';
            }
            return 0;
        }
        Z1Model bare(36), scalar(36);
        // Explicit hypothesis, NOT a measured physical tool COM.
        Vec3 com;com<<.275,0,.10;
        if(argc==2){
            std::string mode(argv[1]);
            if(mode=="offset" || mode=="com_zero" || mode=="com_far" || mode=="endpoint"){
                Vec3 endpoint=Vec3::Zero();
                if(mode=="com_zero")com.setZero();
                if(mode=="com_far")com<<1.,.3,.4;
                if(mode=="endpoint")endpoint<<.275,0,.10;
                Z1Model model(36,endpoint,2.93,com,Mat3::Zero());
                std::cout<<"isolated "<<mode<<" "<<model.inverseDynamics(q,zero,zero,zero).transpose()<<'\n';
                Vec6 bent;bent<<.2,1.1,-1.3,.4,.2,-.3;
                std::cout<<"bent "<<mode<<" "<<model.inverseDynamics(bent,zero,zero,zero).transpose()<<'\n';
            }else if(mode=="bare" || mode=="scalar"){
                Z1Model model(36);
                if(mode=="scalar")model.addLoad(2.93);
                std::cout<<"isolated "<<mode<<" "<<model.inverseDynamics(q,zero,zero,zero).transpose()<<'\n';
            }else throw std::runtime_error("unknown scenario");
            return 0;
        }
        Z1Model offset(36,Vec3::Zero(),2.93,com,Mat3::Zero());
        scalar.addLoad(2.93);
        Vec6 a=bare.inverseDynamics(q,zero,zero,zero);
        Vec6 b=scalar.inverseDynamics(q,zero,zero,zero);
        Vec6 c=offset.inverseDynamics(q,zero,zero,zero);
        if(!a.allFinite() || !b.allFinite() || !c.allFinite())
            throw std::runtime_error("nonfinite dynamics");
        scalar.addLoad(0.);
        Vec6 restored=scalar.inverseDynamics(q,zero,zero,zero);
        std::cout<<std::setprecision(12)<<"robot_io=false model_type=36 q="<<q.transpose()
                 <<"\nbare="<<a.transpose()<<"\nscalar_load_2.93="<<b.transpose()
                 <<"\nhypothetical_offset_tool="<<c.transpose()
                 <<"\nscalar_minus_offset="<<(b-c).transpose()
                 <<"\nafter_addLoad_zero="<<restored.transpose()
                 <<"\nload_reset_error="<<(restored-a).norm()<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
