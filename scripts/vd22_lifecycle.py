"""Local MuJoCo only. Same free base and actuator state across all phases."""
import json
from pathlib import Path
import sys
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend(map(str, (ROOT/'deployment/vd2_real/python', ROOT/'scripts/vision')))
import control as legacy


def check_tube_clearance(phase, body, floor):
    if not np.isfinite(body) or not np.isfinite(floor):
        raise RuntimeError(f'{phase}: nonfinite tube clearance: {body=}, {floor=}')
    # Tracking is a near-ground task: record near misses, stop at contact.
    floor_violation = floor <= 0. if phase == 'tracking' else floor < .003
    if floor_violation or body < .005:
        floor_rule = '> 0' if phase == 'tracking' else '>= 0.003'
        raise RuntimeError(f'{phase}: tube clearance guard: floor={floor:.6f} m (required {floor_rule}), '
                           f'body={body:.6f} m (min 0.005)')


def transported_brake_plane(motion, rear, clock, wall_clock, max_age):
    """Freeze a measured rear plane in *sensor odometry*, retaining both clocks."""
    from vd5_visual_control import _plane
    stamp, wall_stamp=rear['capture_sim_time_s'],rear['capture_timestamp']
    r0,p0=motion.pose_at(stamp)
    plane=_plane(rear['ground_plane_b'])
    n=r0@plane[:3]
    offset=plane[3]-n@p0
    def current():
        now=clock()
        if not (0 <= now-stamp <= max_age and 0 <= wall_clock()-wall_stamp <= max_age):
            return None
        r,p=motion.pose_at(now)
        return np.r_[r.T@n,offset+n@p]
    return current


class LoadedStandSession(legacy.Session):
    """Only the MuJoCo return-to-stand servo uses a load-biased setpoint."""
    def preparation_status(self, now, q):
        status = super().preparation_status(now, q)
        if self.mode == 'return_stand':
            legs = legacy.LEGS
            error = np.abs(q[legs] - self.arrival_legs)
            if not np.all(np.isfinite(error)):
                raise RuntimeError('return_stand: invalid leg pose for arrival check')
            i = int(np.argmax(error))
            joint = legs[i]
            status.update(max_error_rad=float(error[i]), worst_joint=legacy.JOINTS[joint],
                          actual_rad=float(q[joint]), goal_rad=float(self.arrival_legs[i]),
                          servo_reference_rad=float(self.end[joint]))
        return status


class Lifecycle:
    def __init__(self, model, data, adapter, constraint, default, output, names):
        if tuple(names) != legacy.JOINTS:
            raise ValueError('Unexpected actor joint order')
        self.m, self.d, self.adapter, self.constraint = model, data, adapter, constraint
        self.default, self.output = default.copy(), output
        self.s = LoadedStandSession()
        # Per-instance MuJoCo timings; preserve hardware defaults and arrival gates.
        self.s.move_seconds = dict(legacy.MOVE_SECONDS, arm_prepare=2.6, return_stand=.70,
                                   arm_lower=4., lowering=3.5)
        self.g = model.geom('link06_collision_0').id
        self.parts = [i for i in range(model.ngeom) if i != self.g and model.geom_bodyid[i] and
                      (model.geom_contype[i] or (model.geom(i).name or '').startswith('link0')
                       and (model.geom(i).name or '').endswith('_visual_0'))]
        self.floor = model.geom('tape_ground_contact').id
        self.stats = {}
        self.phase = ''
        self.transition_trace = []
        from vd14_motion_compensation import FootLoadSensors
        self.loads = FootLoadSensors(model)
        self.stop_trace = []
        self.gravity_model_data = mujoco.MjData(model)

    def hold_arm_load(self, sensor):
        # Static inverse dynamics from encoders, IMU gravity and the measured
        # tool model. No simulated contact forces, world pose or qfrc_applied.
        phase=self.s.mode
        weight=(1. if phase in ('pre_stand','standing_up','stand_settle','standing') else
                max(0.,1.-(self.d.time-self.s.entered)/2.) if phase=='arm_prepare' else 0.)
        if not weight:
            return
        m,k=self.m,self.gravity_model_data
        gravity=np.asarray(sensor['gravity_b'])
        down=np.array([0.,0.,-1.])
        quat=np.r_[1.+gravity@down,np.cross(gravity,down)]
        if np.linalg.norm(quat)<1e-6:
            raise RuntimeError('Invalid upright attitude for get-up load compensation')
        k.qpos[3:7]=quat/np.linalg.norm(quat)
        k.qpos[m.jnt_qposadr[self.adapter.joint_ids18]]=sensor['q']
        mujoco.mj_forward(m,k)
        joints=self.adapter.joint_ids18[legacy.ARM]
        acts=self.adapter.actuator_ids18[legacy.ARM]
        # Offset only the simulation position-servo command by gravity/Kp.
        self.d.ctrl[acts]+=weight*k.qfrc_bias[m.jnt_dofadr[joints]]/m.actuator_gainprm[acts,0]

    def sample(self, phase):
        m, d = self.m, self.d
        old = m.opt.enableflags
        try:
            m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_NATIVECCD
            body = min(mujoco.mj_geomDistance(m,d,self.g,i,.12,None) for i in self.parts)
            floor = mujoco.mj_geomDistance(m,d,self.g,self.floor,3.,None)
        finally:
            m.opt.enableflags = old
        entry = self.stats.setdefault(phase, dict(start_s=float(d.time), samples=0,
                                      min_body_m=1.,min_floor_m=3.))
        entry.update(samples=entry['samples']+1, min_body_m=min(entry['min_body_m'],body),
                     min_floor_m=min(entry['min_floor_m'],floor), end_s=float(d.time))
        if phase == 'tracking' and 0. < floor < .003:
            entry['near_floor_samples'] = entry.get('near_floor_samples', 0) + 1
        if phase in ('standing_up','stand_settle','standing','braking','return_stand'):
            base=d.body('base_link')
            R=base.xmat.reshape(3,3)
            tcp=R.T@(d.site('tool_tcp').xpos-base.xpos)
            self.transition_trace.append((float(d.time),phase,
                np.degrees(np.arctan2(-R[2,0],np.hypot(R[0,0],R[1,0]))),*tcp))
        check_tube_clearance(phase,body,floor)
        if phase in ('braking','return_stand','arm_lower','lowering'):
            self.stop_trace.append((float(d.time),phase,*self.loads.read(d),
                *d.actuator_force[self.adapter.actuator_ids18[legacy.LEGS]]))
        self.last_floor = floor

    def advance(self):
        x = self.adapter.read_proprioception(self.d)
        prior = self.s.mode
        if prior == 'return_stand':
            self.stats['return_arrival'] = self.s.preparation_status(self.d.time, x['q'])
            quiet=(np.linalg.norm(x['gyro_b'])<.12 and np.max(np.abs(x['qd'][legacy.LEGS]))<.25
                   and x['gravity_b'][2]<-.92)
            if not quiet:
                self.return_quiet_since=None
            elif self.return_quiet_since is None:
                self.return_quiet_since=self.d.time
            elapsed=self.d.time-self.s.entered
            if elapsed>=self.s.move_seconds[prior] and (
                    self.return_quiet_since is None or self.d.time-self.return_quiet_since<.20):
                if elapsed>self.s.move_seconds[prior]+4.:
                    raise RuntimeError('return_stand: legs/IMU did not settle before stow')
                self.s.target=self.s.end.copy()
                self.s.kp,self.s.kd=self.s.end_kp.copy(),self.s.end_kd.copy()
                return
        self.s.advance(self.d.time,x['q'],x['qd'],x['gyro_b'],x['gravity_b'])
        if prior == 'standing_up':
            if self.s.mode == prior:
                u=np.clip((self.d.time-self.s.entered)/legacy.MOVE_SECONDS[prior],0.,1.)
                self.s.target=legacy.blend(self.s.start,self.s.end,u)
                self.s.kp=legacy.blend(legacy.FIXED_KP,legacy.STAND_KP,u)
                self.s.kd=legacy.blend(legacy.FIXED_KD,legacy.STAND_KD,u)
            else:
                self.s.start_kp=self.s.kp=legacy.STAND_KP.copy()
                self.s.start_kd=self.s.kd=legacy.STAND_KD.copy()
        if prior == 'braking' and self.s.mode == 'return_stand':
            self.return_quiet_since=None
            if self.last_floor < .030:
                raise RuntimeError('braking: insufficient floor clearance to return to stand')
            # Start with the last submitted (limited) motor command. Keep its
            # load-bearing bias constant as stiffness changes; interpolating
            # stiffness and deflection separately creates a mid-ramp torque hump.
            legs=legacy.LEGS
            self.stop_q=x['q'][legs].copy()
            self.s.arrival_legs=self.stop_q.copy()
            self.stop_damping=self.s.start_kd[legs]*x['qd'][legs]
            self.stop_tau=self.d.ctrl[self.adapter.actuator_ids18[legs]].copy()
            self.s.end[legs]=self.stop_q+self.stop_tau/self.s.end_kp[legs]
        if self.s.mode=='return_stand':
            legs=legacy.LEGS
            u=(self.d.time-self.s.entered)/self.s.move_seconds['return_stand']
            bias=self.stop_tau+legacy.blend(self.stop_damping,0.,u)
            self.s.target[legs]=self.stop_q+bias/self.s.kp[legs]
        if self.s.mode in ('fault','held'):
            raise RuntimeError(f'{self.s.mode}: {self.s.message}')

    def step(self, target, policy=False, after_step=None):
        for _ in range(4):
            self.adapter.apply_targets(self.d,target)
            if not policy:
                x = self.adapter.read_proprioception(self.d)
                self.hold_arm_load(x)
                L = legacy.LEGS
                self.d.ctrl[self.adapter.actuator_ids18[L]] = np.clip(
                    self.s.kp[L]*(target[L]-x['q'][L])-self.s.kd[L]*x['qd'][L],
                    -self.adapter.effort_limit18[L],self.adapter.effort_limit18[L])
            self.constraint.step(self.d)
            self.sample(self.s.mode)
            if after_step:
                after_step()
        self.display()

    def align_tick(self, visual, after_step, local_pose):
        """Parked legs; damped differential IK from encoders, not free-base truth."""
        from vd5_mujoco_control import quaternion_matrix
        m = self.m
        if not hasattr(self,'fk'):
            self.fk = mujoco.MjData(m)
            self.fk.qpos[:7] = [0,0,0,1,0,0,0]
            self.aligned = 0
            self.align_seq = None
        status = visual['status']
        self.s.mode = 'rear_work_align'
        sensor = self.adapter.read_proprioception(self.d)
        ids = self.adapter.joint_ids18[legacy.ARM]
        self.fk.qpos[m.jnt_qposadr[ids]] = sensor['q'][legacy.ARM]
        mujoco.mj_kinematics(m,self.fk)
        mujoco.mj_comPos(m,self.fk)
        site = m.site('tool_tcp').id
        p = self.fk.site_xpos[site]
        R = self.fk.site_xmat[site].reshape(3,3)
        target = np.array(visual['tool_pose_b'])
        # Offset from the visual work target; the independent floor guard still applies.
        normal = np.asarray(status['ground_plane_b'])[:3]
        offset = target[:3] - p
        lateral = np.linalg.norm(offset - normal*(offset @ normal))
        goal = target[:3] + (.012 + min(.10, 1.2*lateral)) * normal
        dr = quaternion_matrix(target[3:]) @ R.T
        from scipy.spatial.transform import Rotation
        angle = Rotation.from_matrix(dr).as_rotvec()
        Jp, Jr = np.zeros((3,m.nv)), np.zeros((3,m.nv))
        mujoco.mj_jacSite(m,self.fk,Jp,Jr,site)
        J = np.vstack([Jp,.3*Jr])[:,m.jnt_dofadr[ids]]
        err = np.r_[goal-p,.3*angle]
        delta = J.T @ np.linalg.solve(J@J.T+.04**2*np.eye(6),err)
        self.s.target[legacy.ARM] = np.clip(self.s.target[legacy.ARM]+
            np.clip(.05*delta-.018*sensor['qd'][legacy.ARM],-.008,.008),
            m.jnt_range[ids,0],m.jnt_range[ids,1])
        distance = float(np.linalg.norm(target[:3]-p))
        direct = bool(status.get('rear_target_directly_observed'))
        seq = status['source_sequence']
        # Stationary reference, not a replacement frame. Compare a currently
        # supported fit against the initially visible seam point in odometry.
        local_point = local_pose[0] @ np.array(status['target_on_measured_plane_b']) + local_pose[1]
        if not hasattr(self,'align_anchor') and direct:
            self.align_anchor = local_point.copy()
        discrepancy = np.linalg.norm(local_point-self.align_anchor) if hasattr(self,'align_anchor') else None
        supported = seq in status['rear_target_source_sequences']
        stable = ((direct or (local_pose[2] and supported and discrepancy is not None and discrepancy < .020)) and
                  status['startup_blend'] >= .99999 and distance <= .020
                  and np.linalg.norm(angle)<.08 and max(abs(sensor['qd'][legacy.ARM]))<.12)
        if not stable:
            self.aligned = 0
        elif seq != self.align_seq:
            self.aligned += 1
        self.align_seq = seq
        self.stats['rear_alignment'] = dict(error_m=distance,axis_pose_error_rad=float(np.linalg.norm(angle)),
            measured_tcp_b=p.tolist(), work_target_b=target[:3].tolist(), consecutive_frames=self.aligned,
            direct=direct, anchor_difference_m=discrepancy, current_frame_contributed=supported,
            source=status.get('rear_target_source'))
        if self.aligned>=5:
            self.s.mode='ready'
            return True
        self.step(self.s.target,after_step=after_step)
        return False

    def prepare(self, display, keys=None):
        self.display = display
        d, m, s = self.d, self.m, self.s
        prone = self.default.copy()
        prone[:8] = [.294,-.285,.286,-.289,1.214,1.212,1.211,1.212]
        prone[9:13] = [-2.803,-2.804,-2.790,-2.800]
        prone[legacy.ARM] = [0,.3,-.3,0,0,0]
        d.qpos[m.jnt_qposadr[self.adapter.joint_ids18]] = prone
        d.qpos[2] = .1174
        mujoco.mj_forward(m,d)
        self.sample('prone')
        if keys:
            s.target = prone.copy()
            keys.arm('0','趴姿初始帧已暂停：在启动终端按 0 起立，无需回车。')
            while not keys.take('0'):
                self.display()
        s.event('stand',d.time,self.adapter.read_proprioception(d)['q'])
        while s.mode != 'ready':
            if s.mode == 'standing':
                if keys:
                    keys.arm('1','已站稳：按 1 将焊缝枪送到后方工作位。')
                    while not keys.take('1'):
                        self.step(s.target)
                end = s.target.copy()
                # Fixed raised staging pose for this mount; visual support is
                # still required for the final approach and actor handoff.
                end[legacy.ARM] = [0.,1.50,-1.50,.55,0.,0.]
                s.move('arm_prepare',d.time,end,'VD22 encoder preparation target')
            self.advance()
            self.step(s.target)

    def brake_lift(self, elapsed, reference):
        # Evaluate FK/Jacobian at measured angles. Apply each bounded
        # correction to the loaded reference so the servo torque is continuous.
        m,k=self.m,self.gravity_model_data
        ids=self.adapter.joint_ids18[legacy.ARM]
        k.qpos[:7]=[0,0,0,1,0,0,0]
        sensor=self.adapter.read_proprioception(self.d)
        k.qpos[m.jnt_qposadr[ids]]=sensor['q'][legacy.ARM]
        mujoco.mj_kinematics(m,k)
        mujoco.mj_comPos(m,k)
        jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
        mujoco.mj_jacSite(m,k,jp,jr,m.site('tool_tcp').id)
        J=np.vstack([jp,.3*jr])[:,m.jnt_dofadr[ids]]
        up=-np.asarray(sensor['gravity_b'])
        p=k.site('tool_tcp').xpos
        z=float(up@p)  # vertical relative to base origin, not world floor clearance
        if self.brake_z0 is None:
            self.brake_z0=z
        vz=float(up@(jp[:,m.jnt_dofadr[ids]]@sensor['qd'][legacy.ARM]+np.cross(sensor['gyro_b'],p)))
        # 80 mm over 0.8 s with zero endpoint speed, preserving orientation.
        def height(t):
            u=np.clip(t/.8,0.,1.)
            return .080*u*u*(3.-2.*u)
        dt=.02
        feed=(height(elapsed+dt)-height(elapsed))/dt
        measured=z-self.brake_z0
        speed=np.clip(feed+5.*(height(elapsed)-measured)+.35*(feed-vz),0.,.22)
        plane=self.brake_plane() if self.brake_plane is not None else None
        if plane is not None:
            from vd12_visual_control import cylinder_endface_height
            axis=k.site('tool_tcp').xmat.reshape(3,3)[:,0]
            rim=float(plane[:3]@p+plane[3]-cylinder_endface_height(axis,plane,clearance_m=0.))
            closing=min(0.,(rim-self.last_rim)/dt) if self.last_rim is not None else min(0.,vz)
            self.last_rim=rim
            preview=rim+.08*max(-.4,closing)
            speed=max(speed,np.clip(12.*(.025-preview),0.,.22))
            self.stats.setdefault('brake_rim_feedback',[]).append(dict(
                elapsed_s=float(elapsed),estimated_rim_m=rim,preview_m=float(preview)))
        # Slew limit the correction as well as the nominal lift; do not
        # low-pass the independent collision check or delay base braking.
        self.brake_lift_speed+=np.clip(speed-self.brake_lift_speed,-2.*dt,2.*dt)
        step=dt*self.brake_lift_speed
        delta=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(6),np.r_[step*up,np.zeros(3)])
        return np.clip(reference+np.clip(delta,-.02,.02),m.jnt_range[ids,0],m.jnt_range[ids,1])

    def stop(self, target, base_command, brake_actor, brake_plane=None, sample_motion=None):
        d,s = self.d,self.s
        self.brake_z0=None
        self.brake_lift_speed=0.
        self.brake_plane=brake_plane
        self.last_rim=None
        s.event('track',d.time,self.adapter.read_proprioception(d)['q'],True)
        s.target=target.copy()
        s.kp,s.kd=legacy.POLICY_KP.copy(),legacy.POLICY_KD.copy()
        s.brake_velocity=base_command.copy()
        s.event('down',d.time,self.adapter.read_proprioception(d)['q'])
        self.stats['stop_request']=dict(time_s=float(d.time), wrist_rad=float(
            self.adapter.read_proprioception(d)['q'][-1]))
        while s.mode != 'idle':
            self.advance()
            if s.mode == 'braking':
                goal=brake_actor(s.brake_velocity)
                s.brake_arm_target=self.brake_lift(d.time-s.entered,s.brake_arm_target)
                goal[legacy.ARM]=s.brake_arm_target
                s.target=goal
            if s.mode=='arm_lower' and self.phase!='arm_lower' and self.last_floor < .030:
                raise RuntimeError('arm_lower: insufficient floor clearance to begin stow')
            self.phase=s.mode
            update=(sample_motion if s.mode=='braking' and self.brake_plane is not None
                    and self.brake_plane() is not None else None)
            self.step(s.target,policy=s.mode=='braking',after_step=update)

    def save(self):
        import csv
        with (self.output/'stop_support.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(('time_s','phase','FL_N','FR_N','RL_N','RR_N',
                        *(legacy.JOINTS[i]+'_Nm' for i in legacy.LEGS)))
            w.writerows(self.stop_trace)
        with (self.output/'transition_motion.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(('time_s','phase','base_pitch_deg','tcp_b_x_m','tcp_b_y_m','tcp_b_z_m'))
            w.writerows(self.transition_trace)
        (self.output/'lifecycle.json').write_text(json.dumps(self.stats,indent=2))
