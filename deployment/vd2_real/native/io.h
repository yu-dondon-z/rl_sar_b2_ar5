#pragma once
#include <cstdint>
extern "C" {
struct VD2State {
    double b2_time, z1_time, command_time;
    double q[18], dq[18], tau[18], quaternion[4], omega[3];
    std::uint32_t tick, b2_flags, motor_fault[12], motor_lost[12];
    std::int32_t z1_mode, z1_error[6], z1_temperature[6], z1_connected[6], foot_force[4];
    std::uint32_t keys, fault;
    double z1_sent_time,z1_sent_source_time,z1_sent_q[6];
    std::uint64_t z1_sends,z1_suppressed,z1_replies;
    std::uint32_t motor_mode[12], motor_frequency[12], lost_baseline[12];
    std::uint32_t motor_health_ready, motor_health_latched;
    std::uint64_t z1_joint_requests;
    double z1_joint_request_time;
    std::int32_t z1_wire_state,z1_wire_track;
};
struct VD2Command {
    double q[18], policy_blend;
    std::uint32_t mode; // 0: damping/passive, 1: position
    double leg_kp[18], leg_kd[18]; // actor order; arm entries must be zero
    double arm_dq[6]; // SDK joint order, radians/second; JOINTCTRL only
};
const char* vd2_error();
int vd2_open(const char* interface_name, const char* z1_ip, int to_port, int own_port);
int vd2_snapshot(VD2State* state);
int vd22_sensor_snapshot(VD2State* state,double* accelerometer_b);
int vd2_acquire(); // explicit takeover; never called by preview/preflight
int vd22_acquire_checked(); // validates measured start before release and after RPC; never clips
int vd22_select_arm_jointctrl(); // select prepare-only SDK joint tracking; before ownership
int vd22_select_manual_arm(); // leave arm PASSIVE while legs own control
int vd22_select_reference_unfold(); // V12 LOWCMD position branch, half gains
int vd22_reference_unfold_ready();
int vd22_enable_manual_arm(const VD2Command*); // atomic stationary capture, unchanged legs
int vd22_arm_jointctrl_ready(); // observed controller mode acknowledgement
int vd22_current_command(VD2Command* command); // read-only reference/gain snapshot for hold recovery
int vd2_command(const VD2Command* command);
void vd2_close();
int vd2_front_open(const char* interface_name);
int vd2_front_image(unsigned char* bytes, int capacity, double* requested, double* received);
int vd2_offline_check(); // does not initialize a robot transport
// Pure command projection. No writer, ownership change or freshness update.
int vd22_preview_command(const VD2Command*,float* leg_sdk_q,double* arm_sdk_q);
unsigned long vd2_state_size();
unsigned long vd2_command_size();
}
