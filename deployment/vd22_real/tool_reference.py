"""Mount75 tool kinematics in the B2 base frame. No transport or simulator."""
import numpy as np
from scipy.spatial.transform import Rotation


class LoadedTool:
    def __init__(self,link_pose,offset,orientation,limits):
        self.link_pose=link_pose
        self.offset=np.asarray(offset)
        self.orientation=np.asarray(orientation)
        self.limits=np.asarray(limits)
        if self.limits.shape!=(6,2) or not np.isfinite(self.limits).all() or np.any(self.limits[:,0]>=self.limits[:,1]):
            raise ValueError('invalid arm limits')

    def pose(self,q):
        p,r=self.link_pose(q)
        return p+r@self.offset,r@self.orientation

    def jacobian(self,q):
        q=np.asarray(q,dtype=float)
        eps=1e-5
        columns=[]
        for dq in np.eye(6)*eps:
            a,A=self.pose(q-dq)
            b,B=self.pose(q+dq)
            columns.append(np.r_[b-a,Rotation.from_matrix(B@A.T).as_rotvec()]/(2*eps))
        return np.array(columns).T

    def align_reference(self,q,qd,reference,pose,plane):
        """One 50 Hz increment, from the loaded reference, not from measured q."""
        q,qd,reference,pose,plane=map(lambda x:np.asarray(x,dtype=float),(q,qd,reference,pose,plane))
        if any(x.shape!=shape or not np.isfinite(x).all() for x,shape in
               ((q,(6,)),(qd,(6,)),(reference,(6,)),(pose,(7,)),(plane,(4,)))):
            raise ValueError('invalid alignment sample')
        if abs(np.linalg.norm(plane[:3])-1)>.001 or plane[2]<=0 or abs(np.linalg.norm(pose[3:])-1)>.001:
            raise ValueError('invalid ground normal or tool orientation')
        p,R=self.pose(q)
        n=plane[:3]
        offset=pose[:3]-p
        goal=pose[:3]+(.012+min(.10,1.2*np.linalg.norm(offset-n*(offset@n))))*n
        angle=Rotation.from_matrix(Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()@R.T).as_rotvec()
        J=self.jacobian(q)
        J[3:]*=.3
        delta=J.T@np.linalg.solve(J@J.T+.04**2*np.eye(6),np.r_[goal-p,.3*angle])
        target=reference+np.clip(.05*delta-.018*qd,-.008,.008)
        if np.any(target<self.limits[:,0]) or np.any(target>self.limits[:,1]):
            raise ValueError('alignment would exceed mount75 arm limits')
        return target


class BrakeLift:
    """50 Hz braking arm reference; requires a fresh plane in the current base frame."""
    def __init__(self, tool):
        self.tool=tool
        self.start=self.last=self.z0=self.rim=None
        self.speed=0.

    def tick(self,now,q,qd,reference,gravity,gyro,plane):
        from vd12_visual_control import cylinder_endface_height
        q,qd,reference,gravity,gyro,plane=map(lambda a:np.asarray(a,dtype=float),
                                             (q,qd,reference,gravity,gyro,plane))
        if any(x.shape!=shape or not np.isfinite(x).all() for x,shape in
               ((q,(6,)),(qd,(6,)),(reference,(6,)),(gravity,(3,)),(gyro,(3,)),(plane,(4,)))):
            raise ValueError('invalid brake feedback')
        if not np.isfinite(now) or abs(np.linalg.norm(gravity)-1)>.01 or abs(np.linalg.norm(plane[:3])-1)>.001 or plane[2]<=0:
            raise ValueError('invalid brake plane, gravity or clock')
        if self.last is not None and not 0<now-self.last<=.040001:
            raise ValueError('brake feedback interrupted')
        dt=.02 if self.last is None else min(.02,now-self.last)
        p,R=self.tool.pose(q)
        J=self.tool.jacobian(q)
        up=-gravity
        z=p@up
        if self.start is None:self.start,self.z0=now,z
        t=now-self.start
        def height(t):
            u=np.clip(t/.8,0.,1.)
            return .08*u*u*(3-2*u)
        feed=(height(t+dt)-height(t))/dt
        vz=up@(J[:3]@qd+np.cross(gyro,p))
        rim=p@plane[:3]+plane[3]-cylinder_endface_height(R[:,0],plane,clearance_m=0.)
        closing=min(0.,vz if self.rim is None else (rim-self.rim)/(now-self.last))
        wanted=np.clip(max(feed+5*(height(t)-(z-self.z0))+.35*(feed-vz),
                           12*(.025-rim-.08*max(-.4,closing))),0.,.22)
        speed=self.speed+np.clip(wanted-self.speed,-2*dt,2*dt)
        J[3:]*=.3
        delta=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(6),np.r_[speed*dt*up,np.zeros(3)])
        target=reference+np.clip(delta,-.02,.02)
        if np.any(target<self.tool.limits[:,0]) or np.any(target>self.tool.limits[:,1]):
            raise ValueError('brake lift would exceed mount75 arm limits')
        self.last,self.speed,self.rim=now,speed,rim
        return target
