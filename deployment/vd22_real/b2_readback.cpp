// Passive B2 telemetry only. No command publisher, Z1 socket or mode switcher.
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <chrono>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <mutex>
#include <string>

using Msg=unitree_go::msg::dds_::LowState_;
std::mutex m;
std::condition_variable changed;
uint32_t tick=0;
unsigned samples=0;
double pitch=0,roll=0,peak_gyro=0;
std::array<double,4> loads{},calves{};
std::array<double,4> estimated_loads{};
std::array<double,12> joint_q{},joint_dq{};
double first=0,last=0;
bool streaming=false;
bool crc_ok(const Msg& msg){
    uint32_t v=0xffffffff;
    for(size_t i=0;i<sizeof(msg)/4-1;++i){
        uint32_t word;
        std::memcpy(&word,reinterpret_cast<const char*>(&msg)+4*i,4);
        for(uint32_t bit=0x80000000;bit;bit>>=1){
            bool flip=((v>>31)!=0)!=((word&bit)!=0);
            v<<=1;if(flip)v^=0x04c11db7;
        }
    }
    return v==msg.crc();
}
void on_state(const void* data){
    const auto& msg=*static_cast<const Msg*>(data);
    if(!crc_ok(msg))return;
    std::lock_guard<std::mutex> hold(m);
    if(samples && msg.tick()==tick)return;
    const auto& imu=msg.imu_state();
    const auto& q=imu.quaternion();
    double norm=0,g2=0;
    for(auto v:q)norm+=v*v;
    for(auto v:imu.gyroscope())g2+=v*v;
    if(!std::isfinite(norm)||std::abs(norm-1)>.02||!std::isfinite(g2))return;
    for(int i=0;i<12;++i)
        if(!std::isfinite(msg.motor_state()[i].q()) || !std::isfinite(msg.motor_state()[i].dq()))return;
    tick=msg.tick();
    roll=std::atan2(2*(q[0]*q[1]+q[2]*q[3]),norm-2*(q[1]*q[1]+q[2]*q[2]));
    pitch=std::asin(std::fmax(-1.,std::fmin(1.,2*(q[0]*q[2]-q[3]*q[1])/norm)));
    peak_gyro=std::fmax(peak_gyro,std::sqrt(g2));
    for(int i=0;i<4;++i){loads[i]=msg.foot_force()[i];calves[i]=msg.motor_state()[3*i+2].q();}
    for(int i=0;i<4;++i)estimated_loads[i]=msg.foot_force_est()[i];
    for(int i=0;i<12;++i){joint_q[i]=msg.motor_state()[i].q();joint_dq[i]=msg.motor_state()[i].dq();}
    last=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if(!samples)first=last;
    if(streaming){
        std::cout<<std::setprecision(16)<<"{\"receipt\":"<<last<<",\"tick\":"<<tick
                 <<",\"gravity_b\":["<<-2*(q[1]*q[3]-q[0]*q[2])/norm<<","
                 <<-2*(q[2]*q[3]+q[0]*q[1])/norm<<","<<-(norm-2*(q[1]*q[1]+q[2]*q[2]))/norm
                 <<"],\"gyro_norm\":"<<std::sqrt(g2)<<",\"foot_counts_sdk_order\":[";
        for(int i=0;i<4;++i)std::cout<<(i?",":"")<<loads[i];
        std::cout<<"],\"foot_est_counts_sdk_order\":[";
        for(int i=0;i<4;++i)std::cout<<(i?",":"")<<estimated_loads[i];
        std::cout<<"],\"q_sdk_order\":[";
        for(int i=0;i<12;++i)std::cout<<(i?",":"")<<joint_q[i];
        std::cout<<"],\"dq_sdk_order\":[";
        for(int i=0;i<12;++i)std::cout<<(i?",":"")<<joint_dq[i];
        std::cout<<"],\"force_units\":\"raw_integer_unverified\",\"motor_commands_sent\":0}\n"<<std::flush;
    }
    ++samples;changed.notify_one();
}
int main(int argc,char** argv){
    if(argc!=2 && argc!=4){std::cerr<<"usage: b2_readback INTERFACE [--stream SECONDS]\n";return 2;}
    int seconds=0;
    if(argc==4){
        if(std::string(argv[2])!="--stream")return 2;
        try { seconds=std::stoi(argv[3]); } catch(...) { return 2; }
        if(seconds<1 || seconds>120)return 2;
        streaming=true;
    }
    unitree::robot::ChannelFactory::Instance()->Init(0,argv[1]);
    unitree::robot::ChannelSubscriber<Msg> sub("rt/lowstate");
    sub.InitChannel(on_state,1);
    std::unique_lock<std::mutex> lock(m);
    if(streaming){
        changed.wait_for(lock,std::chrono::seconds(seconds),[]{return false;});
        const bool received=samples>0;
        lock.unlock();sub.CloseChannel();return received?0:1;
    }
    if(!changed.wait_for(lock,std::chrono::seconds(5),[]{return samples>=20 && last-first>=.5;})){
        std::cerr<<"no usable half-second of B2 LowState\n";return 1;
    }
    std::cout<<std::setprecision(14)<<"{\"samples\":"<<samples<<",\"last_receipt_monotonic\":"<<last
             <<",\"pitch_deg\":"<<pitch*180/3.141592653589793<<",\"roll_deg\":"<<roll*180/3.141592653589793
             <<",\"peak_gyro_rad_s\":"<<peak_gyro<<",\"calf_q_sdk_order\":[";
    for(int i=0;i<4;++i)std::cout<<(i?",":"")<<calves[i];
    std::cout<<"],\"foot_counts_sdk_order\":[";
    for(int i=0;i<4;++i)std::cout<<(i?",":"")<<loads[i];
    std::cout<<"],\"motor_commands_sent\":0}\n";
    lock.unlock();sub.CloseChannel();
}
