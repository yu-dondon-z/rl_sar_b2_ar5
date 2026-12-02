// Hardware transport only. No policy, vision, world pose, or simulated constraints.
#include "io.h"
#include "reply_paced_udp.h"
#include "control_domains.h"
#include "motor_health.h"
#include "reference_unfold.h"
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/b2/front_video/front_video_client.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/WirelessController_.hpp>
#include <unitree_arm_sdk/control/ctrlComponents.h>
#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace unitree::robot;
using namespace UNITREE_ARM;
using Clock=std::chrono::steady_clock;
double now(){return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
// Actor order -> DDS motor slot; -1 entries are Z1 joint1..6.
constexpr int map[18]={3,0,9,6,4,1,10,7,-1,5,2,11,8,-1,-1,-1,-1,-1};
constexpr int arm[6]={8,13,14,15,16,17};
// Preserve existing SDK RAW gain units, do not equate them with simulated Nm/rad.
const std::vector<double> arm_kp={20,30,30,20,15,10}, arm_kd(6,2000);
constexpr double lower[18]={-.87,-.87,-.87,-.87,-.94,-.94,-.94,-.94,-2.6179939,-2.82,-2.82,-2.82,-2.82,0,-2.8797933,-1.5184364,-1.3439035,-2.7925268};
constexpr double upper[18]={.87,.87,.87,.87,4.69,4.69,4.69,4.69,2.6179939,-.43,-.43,-.43,-.43,2.9670597,0,1.5184364,1.3439035,2.7925268};
std::string error;
std::mutex mutex;
VD2State state{};
VD2Command target{};
MotorHealth motor_health;
std::atomic<double> acquired_at{0};
std::atomic<bool> running{false}, owned{false};
std::atomic<double> last_command{0};
std::atomic<bool> sdk_jointctrl_selected{false}, sdk_jointctrl_acknowledged{false};
std::atomic<bool> manual_arm_pending{false};
std::atomic<bool> reference_unfold_selected{false};
ReferenceUnfold reference_unfold;
double reference_entry[18]{}; // frozen at successful reference-mode acquisition
bool reference_angle_valid(int i,double q,bool startup=false){
    if(!std::isfinite(q))return false;
    double lo=lower[i],hi=upper[i];
    if(reference_unfold_selected && map[i]<0){
        if(startup){lo-=.20;hi+=.20;} // bounded V12-aligned startup tolerance; frozen at capture
        else if(owned){lo=std::min(lo,reference_entry[i]);hi=std::max(hi,reference_entry[i]);}
    }
    return q>=lo-1e-12 && q<=hi+1e-12;
}
std::thread writer;
ChannelPublisherPtr<unitree_go::msg::dds_::LowCmd_> publisher;
ChannelSubscriberPtr<unitree_go::msg::dds_::LowState_> subscriber;
ChannelSubscriberPtr<unitree_go::msg::dds_::WirelessController_> remote_subscriber;
double remote_time=0;
unsigned remote_keys=0;
std::unique_ptr<CtrlComponents> z1;
std::unique_ptr<unitree::robot::b2::FrontVideoClient> front;

std::uint32_t crc(const void* data, size_t words){
    std::uint32_t result=0xffffffff;
    const auto* bytes=static_cast<const unsigned char*>(data);
    for(size_t i=0;i<words;++i){
        std::uint32_t word;std::memcpy(&word,bytes+4*i,4);
        for(std::uint32_t bit=0x80000000;bit;bit>>=1){
            const bool high=result&0x80000000;result<<=1;
            if(high) result^=0x04c11db7;
            if(word&bit) result^=0x04c11db7;
        }
    }
    return result;
}
bool valid(const VD2Command& command){
    for(double v:command.arm_dq)if(!std::isfinite(v) || std::abs(v)>.350001)return false;
    if(command.mode>1 || !std::isfinite(command.policy_blend) || command.policy_blend<0 || command.policy_blend>1) return false;
    for(int i=0;i<18;++i){
        if(!std::isfinite(command.q[i]) || (command.mode && !reference_angle_valid(i,command.q[i]))) return false;
        const double max_kp=i>=9 && i<=12 ? 675 : 450;
        if(!std::isfinite(command.leg_kp[i]) || !std::isfinite(command.leg_kd[i]) ||
           command.leg_kp[i]<0 || command.leg_kp[i]>max_kp ||
           command.leg_kd[i]<0 || command.leg_kd[i]>15) return false;
        if(map[i]<0 && (command.leg_kp[i]!=0 || command.leg_kd[i]!=0)) return false;
    }
    return true;
}

unitree_go::msg::dds_::LowCmd_ b2_packet(const VD2Command& command,bool active){
    unitree_go::msg::dds_::LowCmd_ output{};
    output.head()[0]=0xfe;output.head()[1]=0xef;output.level_flag()=0xff;
    for(auto& motor:output.motor_cmd()){
        motor.mode()=0x0a;motor.q()=2.146e9f;motor.dq()=16000.f;
        motor.kp()=0;motor.kd()=0;motor.tau()=0;
    }
    for(int i=0;i<18;++i) if(map[i]>=0){
        auto& motor=output.motor_cmd()[map[i]];motor.dq()=0;
        motor.kd()=active ? command.leg_kd[i] : 3;
        if(active){motor.q()=command.q[i];motor.kp()=command.leg_kp[i];}
    }
    output.crc()=crc(&output,(sizeof(output)>>2)-1);
    return output;
}

double accelerometer_b[3]{};
void callback(const void* message){
    const auto& data=*static_cast<const unitree_go::msg::dds_::LowState_*>(message);
    if(crc(&data,(sizeof(data)>>2)-1)!=data.crc()) return;
    std::lock_guard<std::mutex> guard(mutex);
    // Duplicated cached DDS packets must not refresh the sensor clock.
    if(state.b2_time && data.tick()==state.tick) return;
    state.b2_time=now();state.tick=data.tick();state.b2_flags=data.bit_flag();
    const auto& radio=data.wireless_remote();
    const bool embedded_valid=radio[0]==0xfe && radio[1]==0xef;
    state.keys=embedded_valid ? static_cast<unsigned>(radio[2]) | (static_cast<unsigned>(radio[3])<<8) :
               now()-remote_time<.5 ? remote_keys : 0;
    if((state.keys&((1u<<1)|(1u<<10)))==((1u<<1)|(1u<<10))) state.fault=5;
    for(int i=0;i<18;++i) if(map[i]>=0){
        const auto& m=data.motor_state()[map[i]];
        state.q[i]=m.q();state.dq[i]=m.dq();state.tau[i]=m.tau_est();
    }
    for(int i=0;i<12;++i){
        const auto& m=data.motor_state()[i];
        state.motor_fault[i]=m.reserve()[0];state.motor_lost[i]=m.lost();
        state.motor_mode[i]=m.mode();state.motor_frequency[i]=m.reserve()[1];
        if(owned && (m.reserve()[0] || !std::isfinite(m.q()) || !std::isfinite(m.dq()))) state.fault=6;
    }
    bool healthy=(state.b2_flags & 0xfau)==0 && (state.b2_flags & 4u);
    // Before takeover there is no command stream from this program. After
    // takeover only captured prone references may run while timeout clears.
    if(owned && now()-acquired_at>.5 && (state.b2_flags&1u))healthy=false;
    for(int i=0;i<12;++i)healthy=healthy && state.motor_fault[i]==0 &&
        state.motor_mode[i]==10 && state.motor_frequency[i]>=400 && state.motor_frequency[i]<=800;
    motor_health.update(state.b2_time,state.tick,state.motor_lost,healthy);
    state.motor_health_ready=motor_health.valid(state.b2_time);
    state.motor_health_latched=motor_health.latched;
    std::copy(motor_health.baseline.begin(),motor_health.baseline.end(),state.lost_baseline);
    if(owned && motor_health.latched && state.fault!=5)state.fault=6;
    for(int i=0;i<4;++i){state.quaternion[i]=data.imu_state().quaternion()[i];state.foot_force[i]=data.foot_force()[i];}
    for(int i=0;i<3;++i){
        state.omega[i]=data.imu_state().gyroscope()[i];
        accelerometer_b[i]=data.imu_state().accelerometer()[i];
    }
}

void remote_callback(const void* message){
    const auto& data=*static_cast<const unitree_go::msg::dds_::WirelessController_*>(message);
    std::lock_guard<std::mutex> guard(mutex);
    remote_time=now();remote_keys=data.keys();
    if((remote_keys&((1u<<1)|(1u<<10)))==((1u<<1)|(1u<<10)))state.fault=5;
}

void arm_position_targets(const VD2Command& cmd,double* result){
    for(int i=0;i<6;++i) result[i]=cmd.q[arm[i]];
}

void io_loop(){
    auto deadline=Clock::now();
    auto* udp=static_cast<ReplyPacedUDP*>(z1->udp);
    while(running){
        deadline+=std::chrono::milliseconds(2);
        VD2State measured;VD2Command command;double source_time;
        {std::lock_guard<std::mutex> guard(mutex);measured=state;command=target;source_time=last_command.load();}
        const double time=now();
        if(owned && !measured.fault){
            unsigned fault=0;
            if(time-last_command.load()>.15)fault=1;
            if(!measured.b2_time || time-measured.b2_time>.10)fault=2;
            if(!measured.z1_time || time-measured.z1_time>.10)fault=3;
            if(fault){std::lock_guard<std::mutex> guard(mutex);state.fault=fault;measured.fault=fault;}
        }
        // Separate leg and arm faults: a Z1-only fault (3,4,7) must NOT drop the
        // healthy legs to damping — that made the whole robot fall when the elbow
        // faulted. Leg faults (1,2,5,6) and B2 motor faults remain whole-body.
        bool b2_motor_fault=false,z1_motor_fault=false;
        b2_motor_fault=measured.motor_health_latched || !measured.motor_health_ready;
        if(owned && time-measured.b2_time>.05){
            std::lock_guard<std::mutex> guard(mutex);
            motor_health.reject();state.motor_health_latched=motor_health.latched;
            b2_motor_fault=true;
        }
        for(int i=0;i<12;++i) if(measured.motor_fault[i])b2_motor_fault=true;
        for(int i=0;i<6;++i) if((measured.z1_error[i]&0x3f) || measured.z1_connected[i])z1_motor_fault=true;
        const bool b2_emergency=(measured.keys&((1u<<1)|(1u<<10)))==((1u<<1)|(1u<<10));
        const auto domains=vd22_fault_domains(owned, time-source_time<=.15,
            measured.b2_time && time-measured.b2_time<=.10,
            measured.z1_time && time-measured.z1_time<=.10,
            b2_emergency,b2_motor_fault,z1_motor_fault);
        const bool global_arm_fault=measured.fault==3 || measured.fault==4 || measured.fault==7;
        const bool leg_active=domains.legs && command.mode==1 &&
            measured.fault!=1 && measured.fault!=2 && measured.fault!=5 && measured.fault!=6;
        const bool arm_active=domains.arm && !global_arm_fault && leg_active && command.mode==1 && !manual_arm_pending;
        if(owned){
            auto output=b2_packet(command,leg_active);
            publisher->Write(output);
        }
        // This thread is the sole Z1 send/receive and gain owner.
        if(manual_arm_pending){
            z1->sendCmd.track=false;
            z1->lowcmd->setPassive();z1->sendCmd.state=ArmFSMState::PASSIVE;
        }else if(arm_active && reference_unfold_selected){
            ReferenceUnfold::Six request{},actual{},tau{},lo{},hi{};
            for(int j=0;j<6;++j){
                request[j]=command.q[arm[j]];actual[j]=measured.q[arm[j]];
                tau[j]=measured.tau[arm[j]];lo[j]=lower[arm[j]];hi[j]=upper[arm[j]];
            }
            try{
                reference_unfold.step(request,actual,tau,lo,hi,time);
            }catch(const std::exception&){
                std::lock_guard<std::mutex> guard(mutex);state.fault=4;
            }
            z1->lowcmd->setControlGain(std::vector<double>(reference_unfold.kp.begin(),reference_unfold.kp.end()),
                                      std::vector<double>(reference_unfold.kw.begin(),reference_unfold.kw.end()));
            for(int j=0;j<6;++j){z1->lowcmd->q[j]=reference_unfold.reference[j];z1->lowcmd->dq[j]=0;z1->lowcmd->tau[j]=0;}
            z1->sendCmd.track=false;z1->sendCmd.state=ArmFSMState::LOWCMD;
        }else if(arm_active && sdk_jointctrl_selected){
            for(int i=0;i<6;++i){
                z1->lowcmd->q[i]=command.q[arm[i]];
                z1->lowcmd->dq[i]=command.arm_dq[i];
                z1->lowcmd->tau[i]=0;
            }
            if(measured.z1_mode==static_cast<int>(ArmFSMState::JOINTCTRL)){
                sdk_jointctrl_acknowledged=true;
                z1->sendCmd.state=ArmFSMState::INVALID;
                z1->sendCmd.track=true;
            }else if(!sdk_jointctrl_acknowledged){
                // Match vendor semantics: keep requesting until mode feedback
                // confirms it, not merely until a UDP send succeeds.
                z1->sendCmd.state=ArmFSMState::JOINTCTRL;
                z1->sendCmd.track=false;
            }else{
                z1->sendCmd.state=ArmFSMState::INVALID;
                z1->sendCmd.track=false;
            }
        }else if(arm_active){
            z1->lowcmd->setControlGain(arm_kp,arm_kd);
            double positions[6];arm_position_targets(command,positions);
            for(int i=0;i<6;++i){z1->lowcmd->q[i]=positions[i];z1->lowcmd->dq[i]=0;z1->lowcmd->tau[i]=0;}
            z1->sendCmd.state=ArmFSMState::LOWCMD;
        }else if(owned && command.mode==1 && leg_active && sdk_jointctrl_selected){
            // Do not force PASSIVE on a Z1-only fault: that transition can
            // release the arm and must never be confused with a hold.
            z1->sendCmd.state=ArmFSMState::INVALID;
            z1->sendCmd.track=false;
        }else{
            z1->sendCmd.track=false;
            z1->lowcmd->setPassive();z1->sendCmd.state=ArmFSMState::PASSIVE;
        }
        udp->source_time=source_time;
        z1->sendRecv(); // No setFsm() here: that can overwrite gains.
        {
            std::lock_guard<std::mutex> guard(mutex);
            if(udp->received>state.z1_time){
                state.z1_time=udp->received;state.z1_mode=static_cast<int>(z1->recvState.state);
                for(int i=0;i<6;++i){
                    state.q[arm[i]]=z1->lowstate->q[i];state.dq[arm[i]]=z1->lowstate->dq[i];state.tau[arm[i]]=z1->lowstate->tau[i];
                    state.z1_error[i]=z1->lowstate->errorstate[i];state.z1_connected[i]=z1->lowstate->isMotorConnected[i];
                    state.z1_temperature[i]=i<static_cast<int>(z1->lowstate->temperature.size()) ?
                        z1->lowstate->temperature[i] : -1;
                    if(owned && ((state.z1_error[i]&0x3f) || state.z1_connected[i] ||
                        !std::isfinite(state.q[arm[i]]) || !std::isfinite(state.dq[arm[i]])))state.fault=7;
                }
            }
            // A requested LOWCMD that never appears is a real actuator fault.
            static double mode_since=0;
            const int expected_mode=sdk_jointctrl_selected ? static_cast<int>(ArmFSMState::JOINTCTRL) :
                                                           static_cast<int>(ArmFSMState::LOWCMD);
            if(arm_active && state.z1_mode!=expected_mode){
                if(!mode_since)mode_since=time;
                if(time-mode_since>(reference_unfold_selected?2.:.5))state.fault=4;
            }else mode_since=0;
            state.command_time=last_command.load();
            state.z1_sent_time=udp->sent_time;state.z1_sent_source_time=udp->sent_source_time;
            std::copy(udp->sent_q,udp->sent_q+6,state.z1_sent_q);
            state.z1_sends=udp->sends;state.z1_suppressed=udp->suppressed;state.z1_replies=udp->replies;
            state.z1_joint_requests=udp->joint_requests;
            state.z1_joint_request_time=udp->joint_request_time;
            state.z1_wire_state=udp->last_state;state.z1_wire_track=udp->last_track;
        }
        std::this_thread::sleep_until(deadline);
        if(Clock::now()>deadline+std::chrono::milliseconds(20)) deadline=Clock::now();
    }
}
template<class Function>int attempt(Function function){
    try{function();return 0;}catch(const std::exception& e){error=e.what();return -1;}
}
}

extern "C" {
const char* vd2_error(){return error.c_str();}
unsigned long vd2_state_size(){return sizeof(VD2State);}
unsigned long vd2_command_size(){return sizeof(VD2Command);}
int vd22_preview_command(const VD2Command* cmd,float* leg_sdk_q,double* arm_sdk_q){
    if(!cmd || !leg_sdk_q || !arm_sdk_q || cmd->mode!=1 || !valid(*cmd))return -1;
    const auto packet=b2_packet(*cmd,true);
    for(int i=0;i<12;++i)leg_sdk_q[i]=packet.motor_cmd()[i].q();
    arm_position_targets(*cmd,arm_sdk_q);
    return 0;
}
int vd2_open(const char* interface_name,const char* ip,int to_port,int own_port){
    return attempt([&]{
        if(running)throw std::runtime_error("IO already open");
        ChannelFactory::Instance()->Init(0,interface_name);
        subscriber=std::make_shared<ChannelSubscriber<unitree_go::msg::dds_::LowState_>>("rt/lowstate");
        subscriber->InitChannel(callback,1);
        remote_subscriber=std::make_shared<ChannelSubscriber<unitree_go::msg::dds_::WirelessController_>>("rt/wirelesscontroller");
        remote_subscriber->InitChannel(remote_callback,1);
        z1=std::make_unique<CtrlComponents>();z1->dt=.002;z1->armModel=nullptr;
        z1->recvState={};z1->sendCmd.track=false;
        z1->udp=new ReplyPacedUDP(ip,to_port,own_port,sizeof(RecvState),BlockYN::NO,1000);
        running=true;writer=std::thread(io_loop);
    });
}
int vd2_snapshot(VD2State* output){
    if(!output)return -1;
    std::lock_guard<std::mutex> guard(mutex);*output=state;return 0;
}
// Additive ABI: retain the original snapshot size/layout and writer unchanged.
int vd22_sensor_snapshot(VD2State* output,double* acc){
    if(!output || !acc)return -1;
    std::lock_guard<std::mutex> guard(mutex);
    *output=state;std::copy(accelerometer_b,accelerometer_b+3,acc);return 0;
}
static int acquire_impl(bool checked){
    return attempt([checked]{
        VD2State measured;vd2_snapshot(&measured);
        auto check_start=[checked](const VD2State& s){
            if(!checked)return;
            if(!s.motor_health_ready || s.motor_health_latched || now()-s.b2_time>.05)
                throw std::runtime_error("B2 requires 3 s stable lost baseline and healthy mode/frequency/status");
            if(s.fault || !s.b2_time || !s.z1_time || now()-s.b2_time>.10 || now()-s.z1_time>.10)
                throw std::runtime_error("VD22 acquisition: feedback unavailable or faulted");
            for(int i=0;i<18;++i)
                if(!std::isfinite(s.q[i]) || !std::isfinite(s.dq[i]) ||
                   !reference_angle_valid(i,s.q[i],true) || std::abs(s.dq[i])>.2)
                    throw std::runtime_error("VD22 acquisition: measured start outside limits or moving; no clipping");
            for(auto fault:s.motor_fault)if(fault)throw std::runtime_error("VD22 acquisition: B2 fault");
            for(int i=0;i<6;++i)if((s.z1_error[i]&63)||s.z1_connected[i])
                throw std::runtime_error("VD22 acquisition: Z1 fault");
        };
        check_start(measured);
        if(!running || owned || measured.fault || now()-measured.b2_time>.10 || now()-measured.z1_time>.10)
            throw std::runtime_error("fresh B2/Z1 state and idle ownership required");
        for(auto fault:measured.motor_fault) if(fault)throw std::runtime_error("B2 motor fault");
        for(int i=0;i<6;++i)if((measured.z1_error[i]&0x3f)||measured.z1_connected[i])throw std::runtime_error("Z1 motor fault");
        publisher=std::make_shared<ChannelPublisher<unitree_go::msg::dds_::LowCmd_>>("rt/lowcmd");publisher->InitChannel();
        unitree::robot::b2::MotionSwitcherClient switcher;switcher.SetTimeout(2.0f);switcher.Init();
        std::string form,name;
        if(switcher.CheckMode(form,name)!=0)throw std::runtime_error("cannot read B2 motion service");
        if(!name.empty() && switcher.ReleaseMode()!=0)throw std::runtime_error("B2 ReleaseMode failed");
        const auto end=Clock::now()+std::chrono::seconds(3);
        while(Clock::now()<end){
            if(switcher.CheckMode(form,name)==0 && name.empty())break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if(!name.empty())throw std::runtime_error("B2 motion service still owns control");
        // RPCs can take time. The first captured hold uses the latest sensor
        // sample, rather than the pre-RPC joint angles.
        vd2_snapshot(&measured);
        check_start(measured);
        {std::lock_guard<std::mutex> guard(mutex);
            if(!motor_health.freeze(now()))throw std::runtime_error("B2 health changed during acquisition");
            std::copy(measured.q,measured.q+18,target.q);target.policy_blend=0;target.mode=1;
            for(int i=0;i<18;++i){
                target.leg_kp[i]=map[i]<0 ? 0 : i>=9 && i<=12 ? 300 : 200;
                target.leg_kd[i]=map[i]<0 ? 0 : 3;
            }
        }
        acquired_at=now();last_command=now();
        if(reference_unfold_selected){
            std::copy(measured.q,measured.q+18,reference_entry);
            ReferenceUnfold::Six entry{};for(int j=0;j<6;++j)entry[j]=measured.q[arm[j]];
            reference_unfold.capture(entry,acquired_at);
        }
        owned=true;
    });
}
int vd2_acquire(){return acquire_impl(false);}
int vd22_acquire_checked(){return acquire_impl(true);}
int vd22_select_arm_jointctrl(){return attempt([]{
    if(!running || owned)throw std::runtime_error("JOINTCTRL selection requires open IO before ownership");
    VD2State measured;vd2_snapshot(&measured);
    if(measured.fault || !measured.z1_time || now()-measured.z1_time>.10 ||
       measured.z1_mode!=static_cast<int>(ArmFSMState::PASSIVE))
        throw std::runtime_error("JOINTCTRL requires fresh nonfaulted PASSIVE feedback");
    sdk_jointctrl_acknowledged=false;sdk_jointctrl_selected=true;
});}
int vd22_select_manual_arm(){return attempt([]{
    if(!running || owned)throw std::runtime_error("manual arm selection requires idle IO");
    VD2State s;vd2_snapshot(&s);
    if(s.fault || now()-s.z1_time>.1 || s.z1_mode!=1)
        throw std::runtime_error("manual selection requires healthy fresh PASSIVE state");
    manual_arm_pending=true;
});}
int vd22_select_reference_unfold(){return attempt([]{
    if(!running || owned || manual_arm_pending || sdk_jointctrl_selected)
        throw std::runtime_error("reference unfold selection requires idle sole owner");
    reference_unfold_selected=true;
});}
int vd22_reference_unfold_ready(){
    VD2State s;vd2_snapshot(&s);
    if(!reference_unfold_selected || s.fault || now()-s.z1_time>.1)return -1;
    return s.z1_mode==16 && s.motor_health_ready && !(s.b2_flags&1u)?1:0;
}
int vd22_enable_manual_arm(const VD2Command* captured){return attempt([&]{
    if(!captured || !valid(*captured))throw std::runtime_error("invalid manual capture");
    std::lock_guard<std::mutex> guard(mutex);
    if(!owned || !manual_arm_pending || state.fault || now()-state.z1_time>.1 ||
       now()-state.b2_time>.05 || !state.motor_health_ready || state.z1_mode!=1)
        throw std::runtime_error("manual capture requires fresh healthy PASSIVE feedback");
    for(int j=0;j<6;++j){
        if((state.z1_error[j]&63) || state.z1_connected[j] || std::abs(state.dq[arm[j]])>.12 ||
           std::abs(captured->q[arm[j]]-state.q[arm[j]])>.01 || captured->arm_dq[j]!=0.)
            throw std::runtime_error("arm moved or faulted during manual capture");
    }
    for(int i=0;i<18;++i)if(map[i]>=0 &&
        (captured->q[i]!=target.q[i] || captured->leg_kp[i]!=target.leg_kp[i] || captured->leg_kd[i]!=target.leg_kd[i]))
        throw std::runtime_error("manual capture cannot change leg reference");
    target=*captured;last_command=now();
    sdk_jointctrl_acknowledged=false;sdk_jointctrl_selected=true;
    manual_arm_pending=false;
});}
int vd22_arm_jointctrl_ready(){
    VD2State measured;vd2_snapshot(&measured);
    if(!sdk_jointctrl_selected || measured.fault || !measured.z1_time || now()-measured.z1_time>.10)return -1;
    return measured.z1_mode==static_cast<int>(ArmFSMState::JOINTCTRL) &&
        measured.motor_health_ready && !(measured.b2_flags&1u) ? 1 : 0;
}
int vd22_current_command(VD2Command* command){
    if(!command || !owned)return -1;
    std::lock_guard<std::mutex> guard(mutex);*command=target;return 0;
}
int vd2_command(const VD2Command* command){
    if(!command || !valid(*command)){error="nonfinite/out-of-limit actuator target";return -1;}
    std::lock_guard<std::mutex> guard(mutex);target=*command;last_command=now();return 0;
}
void vd2_close(){
    if(owned){VD2Command damping{};vd2_command(&damping);std::this_thread::sleep_for(std::chrono::milliseconds(100));}
    running=false;if(writer.joinable())writer.join();
    if(subscriber)subscriber->CloseChannel();
    if(remote_subscriber)remote_subscriber->CloseChannel();
    publisher.reset();subscriber.reset();remote_subscriber.reset();z1.reset();owned=false;
    sdk_jointctrl_selected=false;sdk_jointctrl_acknowledged=false;
    manual_arm_pending=false;
    reference_unfold_selected=false;
}
int vd2_front_open(const char* interface_name){
    return attempt([&]{ChannelFactory::Instance()->Init(0,interface_name);front=std::make_unique<unitree::robot::b2::FrontVideoClient>();front->SetTimeout(1.0f);front->Init();});
}
int vd2_front_image(unsigned char* bytes,int capacity,double* requested,double* received){
    if(!front)return -1;
    std::vector<std::uint8_t> sample;
    *requested=now();const int result=front->GetImageSample(sample);*received=now();
    if(result || sample.empty() || sample.size()>static_cast<size_t>(capacity))return -1;
    std::memcpy(bytes,sample.data(),sample.size());return static_cast<int>(sample.size());
}
int vd2_offline_check(){
    VD2Command command{};
    const double defaults[18]={.1,-.1,.1,-.1,.8,.8,1,1,0,-1.5,-1.5,-1.5,-1.5,2.55,-1.6,-1.4,0,0};
    std::copy(defaults,defaults+18,command.q);command.mode=1;
    if(!valid(command))return 1;
    command.q[13]=-1;if(valid(command))return 2;command.q[13]=defaults[13];
    bool slots[12]={};for(int m:map)if(m>=0){if(m>=12 || slots[m])return 3;slots[m]=true;}
    for(bool slot:slots)if(!slot)return 4;
    const std::uint32_t zero=0;if(crc(&zero,1)!=0xc704dd7b)return 5;
    // Exercise the EXACT packet builder used by the 500 Hz writer, including
    // damping fallback and all 12 policy-to-DDS routes. No transports opened.
    for(int i=0;i<18;++i)if(map[i]>=0){
        command.leg_kp[i]=i>=9 && i<=12 ? 675 : 450;command.leg_kd[i]=15;
    }
    const auto packet=b2_packet(command,true),damping=b2_packet(command,false);
    for(int i=0;i<18;++i)if(map[i]>=0){
        const auto& m=packet.motor_cmd()[map[i]];
        if(std::abs(m.q()-command.q[i])>1.e-6 || m.kp()!=command.leg_kp[i] ||
           m.kd()!=command.leg_kd[i] || m.dq()!=0 || m.tau()!=0 || m.mode()!=0x0a)return 6;
        if(damping.motor_cmd()[map[i]].kp()!=0 || damping.motor_cmd()[map[i]].kd()!=3)return 7;
    }
    if(packet.crc()!=crc(&packet,(sizeof(packet)>>2)-1))return 8;
    // Reference-only startup tolerance and frozen command envelope. No IO.
    reference_unfold_selected=true;
    bool capture_ok=reference_angle_valid(13,-.054226,true) &&
        reference_angle_valid(14,.105249,true) &&
        !reference_angle_valid(13,-.21,true) && !reference_angle_valid(0,lower[0]-.001,true);
    reference_entry[13]=-.054226;owned=true;
    command.q[13]=reference_entry[13];
    capture_ok=capture_ok && valid(command);
    command.q[13]-=.001;capture_ok=capture_ok && !valid(command);
    owned=false;reference_unfold_selected=false;
    if(!capture_ok)return 9;
    return 0;
}
}
