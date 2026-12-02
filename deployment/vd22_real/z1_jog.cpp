// Standalone Z1 commissioning. No B2 DDS, policy, vision or automatic controller launch.
#include "reply_paced_udp.h"
#include <linux/input.h>
#include <sys/ioctl.h>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

using namespace UNITREE_ARM;
using Six=std::array<double,6>;
volatile sig_atomic_t stop_requested=0;
void signal_stop(int){stop_requested=1;}
const Six lo={-2.6179939,0,-2.8797933,-1.5184364,-1.3439035,-2.7925268};
const Six hi={2.6179939,2.9670597,0,1.5184364,1.3439035,2.7925268};

struct Reference {
    Six start{},q{},v{};
    bool latched=true;
    void initialize(const Six& measured){
        for(int j=0;j<6;++j)
            if(!std::isfinite(measured[j]) || measured[j]<lo[j] || measured[j]>hi[j])
                throw std::runtime_error("encoder outside physical limits");
        start=q=measured;v.fill(0);latched=true;
    }
    void tick(int joint,int direction,bool held,double dt){
        if(!std::isfinite(dt)||dt<=0||dt>.020){latched=true;v.fill(0);return;}
        for(int j=0;j<6;++j){
            const double desired=(!latched && held && j==joint)?direction*.02:0.;
            v[j]+=std::clamp(desired-v[j],-.10*dt,.10*dt);
            const double low=std::max(lo[j]+.002,start[j]-.05);
            const double high=std::min(hi[j]-.002,start[j]+.05);
            const double next=q[j]+v[j]*dt;
            // Never jump away from a measured starting point on a limit.
            if((v[j]<0 && next<low)||(v[j]>0 && next>high)){v[j]=0;continue;}
            q[j]=next;
        }
    }
};
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
int self_test(){
    Reference p;Six init={0,1,-1,0,0,0};p.initialize(init);
    p.tick(0,1,true,.002);require(p.q==init,"latched start moved");
    p.latched=false;
    for(int i=0;i<100;++i)p.tick(0,1,true,.002);
    double release=p.q[0];
    for(int i=0;i<110;++i)p.tick(0,0,false,.002);
    require(p.v[0]==0 && p.q[0]-release<.0021,"release braking failed");
    auto held=p.q;for(int i=0;i<100;++i)p.tick(0,0,false,.002);
    require(p.q==held,"holding reference drifted");
    for(int i=0;i<10000;++i)p.tick(0,1,true,.002);
    require(p.q[0]<=.05 && p.q[1]==init[1],"travel cap or joint isolation failed");
    p.latched=true;held=p.q;for(int i=0;i<100;++i)p.tick(0,-1,true,.002);
    require(p.q==held,"stop latch restarted");
    p.latched=false;p.tick(0,1,true,.2);require(p.latched,"loop gap did not latch");
    p.initialize(init);p.latched=false;
    for(int i=0;i<100;++i)p.tick(0,1,true,.002);
    p.latched=true;release=p.q[0];
    for(int i=0;i<110;++i)p.tick(0,1,true,.002);
    require(p.v[0]==0 && p.q[0]-release<.0021,"Ctrl+C stop braking failed");
    bool rejected=false;
    try {init[0]=NAN;p.initialize(init);}catch(...){rejected=true;}
    require(rejected,"nonfinite encoder accepted");
    std::cout<<"PASS: release deceleration, hold, stop latch, 0.05 rad excursion, loop gap; no transports\n";
    return 0;
}

struct Keyboard {
    int fd=-1;
    std::array<unsigned char,(KEY_MAX+8)/8> bits{};
    explicit Keyboard(const char* path){
        fd=open(path,O_RDONLY|O_NONBLOCK|O_CLOEXEC);
        if(fd<0)throw std::runtime_error("cannot open LOCAL PC4 keyboard event device");
        if(flock(fd,LOCK_EX|LOCK_NB))throw std::runtime_error("keyboard is already used");
    }
    ~Keyboard(){if(fd>=0)close(fd);}
    bool down(unsigned k)const{return bits[k/8]&(1u<<(k%8));}
    bool sample(){
        input_event events[32];
        while(read(fd,events,sizeof(events))>0){}
        return ioctl(fd,EVIOCGKEY(bits.size()),bits.data())>=0;
    }
};

int main(int argc,char** argv){
    try {
        if(argc==2 && std::string(argv[1])=="--self-test")return self_test();
        if(argc!=4 || std::string(argv[1])!="--supported-commissioning" ||
                std::string(argv[2])!="--keyboard"){
            std::cerr<<"Default: NO communication. Use --self-test.\n"
                     <<"Live commissioning requires independently supported arm/tool, verified stop provisions,\n"
                     <<"existing z1_ctrl and exclusive SDK ports. Startup sends PASSIVE.\n"
                     <<"--supported-commissioning --keyboard /dev/input/by-id/...-event-kbd\n";
            return 2;
        }
        char host[128]{};gethostname(host,sizeof(host)-1);
        require(std::string(host)=="unitree-b2-pc4","live requires PC4");
        Keyboard keys(argv[3]);
        require(keys.sample(),"keyboard unavailable");
        // Confirm this is a keyboard, not a mouse or unrelated input device.
        std::array<unsigned char,(KEY_MAX+8)/8> capabilities{};
        require(ioctl(keys.fd,EVIOCGBIT(EV_KEY,capabilities.size()),capabilities.data())>=0,
                "cannot inspect keyboard capabilities");
        for(int key:{KEY_SPACE,KEY_UP,KEY_DOWN,KEY_R,KEY_ESC})
            require(capabilities[key/8]&(1u<<(key%8)),"device lacks required keys");
        require(!keys.down(KEY_SPACE)&&!keys.down(KEY_UP)&&!keys.down(KEY_DOWN),"release controls first");
        int lockfd=open("/tmp/vd22_z1_jog.lock",O_CREAT|O_RDWR|O_CLOEXEC,0600);
        require(lockfd>=0 && flock(lockfd,LOCK_EX|LOCK_NB)==0,"jog already running");
        signal(SIGINT,signal_stop);signal(SIGTERM,signal_stop);signal(SIGHUP,signal_stop);
        CtrlComponents arm;arm.dt=.002;arm.armModel=nullptr;arm.recvState={};arm.sendCmd.track=false;
        auto* udp=new ReplyPacedUDP("127.0.0.1",8071,8072,sizeof(RecvState),BlockYN::NO,1000);
        arm.udp=udp;
        std::cout<<"PASSIVE handshake; support must remain in place. No B2 commands.\n"<<std::flush;
        double begin=ReplyPacedUDP::clock_now(),quiet=0,last_reply=0;
        Six measured{};
        while(ReplyPacedUDP::clock_now()-begin<4.){
            arm.lowcmd->setPassive();arm.sendCmd.state=ArmFSMState::PASSIVE;arm.sendRecv();
            const double now=ReplyPacedUDP::clock_now();
            if(stop_requested)throw std::runtime_error("cancelled before position control");
            if(udp->received>last_reply){
                last_reply=udp->received;bool good=true;
                for(int j=0;j<6;++j){
                    measured[j]=arm.lowstate->q[j];
                    good &= std::isfinite(measured[j]) && std::isfinite(arm.lowstate->dq[j]) &&
                        std::abs(arm.lowstate->dq[j])<.05 && !(arm.lowstate->errorstate[j]&63) &&
                        !arm.lowstate->isMotorConnected[j];
                }
                if(!good)quiet=0;else if(!quiet)quiet=now;
                if(quiet && now-quiet>.5)break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        require(quiet && ReplyPacedUDP::clock_now()-quiet>=.5 &&
                ReplyPacedUDP::clock_now()-udp->received<.1,"fresh stationary Z1 feedback required");
        Reference plan;plan.initialize(measured);
        std::cout<<"Position hold active. LOCAL keyboard: 1..6 select, R enable, SPACE+UP/DOWN jog.\n"
                 <<"Release SPACE/arrows: decelerate and hold. Ctrl+C/Esc: latched hold, process stays alive.\n"
                 <<"R after releasing keys enables again. Max speed .02 rad/s; total excursion .05 rad.\n"
                 <<"SHIFT+P for 2 seconds in stopped/latching state: PASSIVE/exit ONLY with independent support.\n"
                 <<"SIGKILL/power loss/controller failure CANNOT guarantee holding.\n"<<std::flush;
        bool prev_r=false,fault=false;int joint=0;
        double release_since=0,vector_changed=0;
        std::array<double,18> previous_vector{};bool have_vector=false;
        double last=ReplyPacedUDP::clock_now(),mode_wait=last,report=0;
        const std::vector<double> kp={20,30,30,20,15,10},kd(6,2000);
        while(true){
            const double now=ReplyPacedUDP::clock_now(),dt=now-last;last=now;
            const bool keyboard_ok=keys.sample();
            const bool enabled=keyboard_ok&&keys.down(KEY_SPACE);
            const bool arrows=keyboard_ok&&(keys.down(KEY_UP)||keys.down(KEY_DOWN));
            const bool stopping=stop_requested || !keyboard_ok || keys.down(KEY_ESC);
            if(stopping){
                plan.latched=true;stop_requested=0;
            }
            if(!keyboard_ok)fault=true;
            if(now-udp->received>.1)fault=true;
            std::array<double,18> vector{};
            double speed=0;
            for(int j=0;j<6;++j){
                if(!std::isfinite(arm.lowstate->q[j])||!std::isfinite(arm.lowstate->dq[j])||
                   (arm.lowstate->errorstate[j]&63)||arm.lowstate->isMotorConnected[j]||
                   std::abs(arm.lowstate->q[j]-plan.q[j])>.10)fault=true;
                vector[j]=arm.lowstate->q[j];vector[j+6]=arm.lowstate->dq[j];vector[j+12]=arm.lowstate->tau[j];
                if(!std::isfinite(vector[j+12]))fault=true;
                speed=std::max(speed,std::abs(vector[j+6]));
            }
            if(!have_vector || vector!=previous_vector){previous_vector=vector;vector_changed=now;have_vector=true;}
            if(now-vector_changed>=.2 && speed>.05)fault=true;
            if(now-mode_wait>.5 && arm.recvState.state!=ArmFSMState::LOWCMD)fault=true;
            if(fault){plan.latched=true;plan.v.fill(0);}
            if(!enabled&&!arrows){
                for(int j=0;j<6;++j)if(keys.down(KEY_1+j))joint=j;
                if(keys.down(KEY_R)&&!prev_r&&!fault&&!stopping)plan.latched=false;
            }
            bool stopped=std::all_of(plan.v.begin(),plan.v.end(),[](double v){return v==0.;});
            bool release=keyboard_ok&&!enabled&&!arrows&&keys.down(KEY_P)&&
                (keys.down(KEY_LEFTSHIFT)||keys.down(KEY_RIGHTSHIFT))&&plan.latched&&stopped;
            if(!release)release_since=0;else if(!release_since)release_since=now;
            if(release_since && now-release_since>=2.){
                arm.lowcmd->setPassive();arm.sendCmd.state=ArmFSMState::PASSIVE;arm.sendRecv();
                std::cout<<"Explicit PASSIVE release sent; no position hold after exit.\n";break;
            }
            prev_r=keys.down(KEY_R);
            int direction=(keys.down(KEY_UP)?1:0)-(keys.down(KEY_DOWN)?1:0);
            plan.tick(joint,direction,enabled,dt);
            arm.lowcmd->setControlGain(kp,kd);
            for(int j=0;j<6;++j){arm.lowcmd->q[j]=plan.q[j];arm.lowcmd->dq[j]=0;arm.lowcmd->tau[j]=0;}
            arm.sendCmd.state=ArmFSMState::LOWCMD;udp->source_time=now;arm.sendRecv();
            if(now-report>1.){
                std::cout<<"joint="<<joint+1<<" state="<<(fault?"FAULT_HOLD":plan.latched?"LATCHED_HOLD":enabled&&direction?"JOG":"HOLD")
                         <<" reference="<<plan.q[joint]<<" reply_age_ms="<<1000*(ReplyPacedUDP::clock_now()-udp->received)
                         <<" (reply age is NOT motor sample age)\n"<<std::flush;report=now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
