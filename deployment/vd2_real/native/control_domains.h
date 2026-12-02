#pragma once

struct VD22FaultDomains {
    bool legs;
    bool arm;
};

// The B2 support chain is independent of a Z1-only failure. B2 safety
// faults still disable the legs and therefore the coupled whole-body action.
inline VD22FaultDomains vd22_fault_domains(bool owned, bool command_fresh,
        bool b2_fresh, bool z1_fresh, bool b2_emergency,
        bool b2_motor_fault, bool z1_motor_fault) {
    const bool leg_fault = !command_fresh || !b2_fresh || b2_emergency || b2_motor_fault;
    const bool arm_fault = leg_fault || !z1_fresh || z1_motor_fault;
    return {owned && !leg_fault, owned && !arm_fault};
}
