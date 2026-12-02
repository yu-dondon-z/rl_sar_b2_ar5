"""Conservative URDF collision-envelope checks from actual encoder feedback.

Ground is a flat-support estimate from loaded feet and gravity, not a sensor
measurement of gun clearance. Missing arm collision shapes remain a model limit.
"""
import xml.etree.ElementTree as ET
import numpy as np
from vd5_gun_mask import origin, rotation
from vd14_motion_compensation import LegKinematics


def primitive_projection(points, kind, half):
    """Closest points on the solid URDF primitive, in its local frame."""
    if kind == 'box':
        return np.clip(points, -half, half)
    result = points.copy()
    dimensions = 2 if kind == 'cylinder' else 3
    radial = np.linalg.norm(points[:, :dimensions], axis=1)
    scale = np.minimum(1., half[0]/np.maximum(radial, 1e-30))
    result[:, :dimensions] *= scale[:, None]
    if kind == 'cylinder':
        result[:, 2] = np.clip(points[:, 2], -half[2], half[2])
    return result


def primitive_support(directions, kind, half):
    """Support radius of a centered primitive along unit directions."""
    if kind == 'box':
        return abs(directions)@half
    if kind == 'cylinder':
        return half[0]*np.linalg.norm(directions[:, :2], axis=1)+half[2]*abs(directions[:, 2])
    return half[0]*np.linalg.norm(directions, axis=1)


def tube_primitive_lower_bound(center, axis, radius, length, points,
                               body_center, body_rotation, kind, half):
    """Certified separation lower bound, not a mesh-distance measurement.

    Ball-cover bound uses exact point-to-primitive distances. Separating planes
    use support functions of the entire finite cylinders (no box enlargement).
    Each bound is conservative independently; their maximum remains so.
    No numerical optimizer runs in the control loop.
    """
    local = (points-body_center)@body_rotation
    residual = local-primitive_projection(local, kind, half)
    distance = np.linalg.norm(residual, axis=1)
    cover = np.hypot(radius, length/(2*(len(points)-1)))
    lower = float(distance.min()-cover)
    # Refine separating-plane directions locally without an iterative solver.
    # These samples only select normals; the support gap always covers the
    # complete cylinder, so no sampling-based safety claim is needed here.
    nearest = int(np.argmin(distance))
    step = length/(len(points)-1)
    t0 = -length/2+nearest*step
    t = np.linspace(max(-length/2,t0-step), min(length/2,t0+step), 33)
    refined = (center+t[:,None]*axis-body_center)@body_rotation
    residual = np.concatenate((residual, refined-primitive_projection(refined,kind,half)))
    distance = np.linalg.norm(residual, axis=1)
    valid = distance > 1e-12
    if np.any(valid):
        normals = residual[valid]/distance[valid, None]
        world = normals@body_rotation.T
        axial = np.clip(world@axis, -1., 1.)
        gun_support = length/2*abs(axial)+radius*np.sqrt(np.maximum(0., 1-axial**2))
        gaps = world@(center-body_center)-gun_support-primitive_support(normals, kind, half)
        lower = max(lower, float(gaps.max())-1e-9)
        # Fixed-size directional refinement near cylinder caps. Every tested
        # direction independently certifies its gap; convergence is not needed
        # for safety. This is bounded work, not a tolerance-driven solver.
        direction = world[int(np.argmax(gaps))]
        for step in (.1, .03, .01, .003, .001, .0003):
            candidates = direction+step*np.vstack((np.zeros(3),np.eye(3),-np.eye(3)))
            candidates /= np.linalg.norm(candidates,axis=1)[:,None]
            axial = np.clip(candidates@axis,-1.,1.)
            gun_support = length/2*abs(axial)+radius*np.sqrt(np.maximum(0.,1-axial**2))
            gaps = candidates@(center-body_center)-gun_support-primitive_support(candidates@body_rotation,kind,half)
            index = int(np.argmax(gaps));direction = candidates[index]
            lower = max(lower,float(gaps[index])-1e-9)
    return lower


class MountedClearance:
    def __init__(self, urdf, names):
        self.names = list(names)
        self.legs = LegKinematics(urdf, names)
        root = ET.parse(urdf).getroot()
        self.joints = list(root.findall('joint'))
        self.parts = []
        self.part_kinds = []
        self.tube = None
        for link in root.findall('link'):
            for collision in link.findall('collision'):
                geometry = collision.find('geometry')[0]
                kind = geometry.tag
                if kind == 'box':
                    half = np.fromstring(geometry.get('size'), sep=' ')/2
                elif kind == 'cylinder':
                    half = np.array([float(geometry.get('radius'))]*2+[float(geometry.get('length'))/2])
                elif kind == 'sphere':
                    half = np.full(3, float(geometry.get('radius')))
                else:
                    raise ValueError('unhandled collision primitive: '+kind)
                item = (link.get('name'), *origin(collision), half)
                if link.get('name') == 'link06':
                    if kind != 'cylinder' or self.tube is not None:
                        raise ValueError('expected one cylindrical gun collision')
                    self.tube = item
                else:
                    self.parts.append(item)
                    self.part_kinds.append(kind)
        if self.tube is None or not np.allclose(self.tube[3], [.028,.028,.55]):
            raise ValueError('mount75 gun dimensions differ')
        self.last = {}

    def poses(self, q):
        values = dict(zip(self.names, q))
        poses = {'base_link': (np.zeros(3), np.eye(3))}
        remaining = self.joints.copy()
        while remaining:
            count = len(remaining)
            for joint in remaining.copy():
                parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
                if parent not in poses:
                    continue
                p, R = poses[parent]
                off, fixed = origin(joint)
                p, R = p+R@off, R@fixed
                if joint.get('type') != 'fixed':
                    name = joint.get('name')
                    if name not in values or joint.get('type') != 'revolute':
                        raise ValueError('unknown moving joint: '+name)
                    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                    R = R@rotation(axis, values[name])
                poses[child] = (p, R)
                remaining.remove(joint)
            if len(remaining) == count:
                raise ValueError('disconnected model tree')
        return poses

    def __call__(self, q, sensor):
        q = np.asarray(q)
        gravity = np.asarray(sensor['gravity_b'])
        loads = np.asarray(sensor['foot_load_n'])
        if (q.shape != (18,) or gravity.shape != (3,) or loads.shape != (4,)
                or not np.isfinite(np.r_[q,gravity,loads]).all()
                or abs(np.linalg.norm(gravity)-1) > .001 or np.any(loads < 0)):
            return False
        # Use measured legs to locate the support plane, even for a proposed q.
        feet, _, _ = self.legs.evaluate(sensor['q'], sensor['qd'])
        loaded = loads > 20.
        if loaded.sum() < 2:
            self.last = dict(valid=False, reason='insufficient measured support for floor estimate')
            return False
        n = -gravity
        heights = .032-feet[loaded]@n
        if np.ptp(heights) > .025:
            self.last = dict(valid=False, reason='loaded feet disagree on flat floor')
            return False
        offset = float(np.min(heights))  # Higher floor is conservative.
        return self._check(q, n, offset, 'loaded_feet_and_gravity_flat_floor_estimate',
                           floor_min=getattr(self, 'floor_min', .003))

    def _check(self, q, n, offset, source, floor_min=.003):
        poses = self.poses(q)
        link, off, fixed, half = self.tube
        p, R = poses[link]
        center, axis = p+R@off, (R@fixed)[:,2]
        radius, length = half[0], 2*half[2]
        floor = float(n@center+offset-half[2]*abs(n@axis)-radius*np.sqrt(max(0., 1-(n@axis)**2)))
        # Cylinder/sphere primitives retain their URDF geometry, not boxes.
        points = center+np.linspace(-length/2, length/2, 111)[:,None]*axis
        body = float('inf')
        nearest = None
        for index, ((link, off, fixed, size), kind) in enumerate(zip(self.parts, self.part_kinds)):
            p, R = poses[link]
            body_center, body_rotation = p+R@off, R@fixed
            local = (points-body_center)@body_rotation
            lower = float(np.linalg.norm(np.maximum(abs(local)-size, 0), axis=1).min()
                          -np.hypot(radius, length/220))
            # Cheap enclosing-box bound suffices far from the safety boundary.
            if lower < .015:
                lower = max(lower, tube_primitive_lower_bound(center, axis, radius, length, points,
                            body_center, body_rotation, kind, size))
            if lower < body:
                body, nearest = lower, dict(link=link, part_index=index, primitive=kind)
        self.last = dict(valid=bool(floor>=floor_min and body>=.005),
            floor_lower_bound_m=floor, body_lower_bound_m=body,
            nearest_body=nearest, body_method='primitive_support_and_ball_cover_lower_bound',
            plane_b=[*map(float,n),offset], plane_source=source)
        return self.last['valid']


class AboveBaseClearance(MountedClearance):
    """Preparation: supported-foot floor estimate, conservative prone fallback.

    Under the explicit assumption of a level clear floor below the base origin,
    this plane is higher than the floor, so its clearance is conservative.
    It is NOT a measured ground plane and cannot be used to approach the seam.
    Body collision checks are identical to the full runtime.
    """
    floor_min = .03

    def __call__(self, q, sensor):
        q=np.asarray(q,dtype=float)
        gravity=np.asarray(sensor['gravity_b'],dtype=float)
        if (q.shape!=(18,) or gravity.shape!=(3,) or not np.isfinite(np.r_[q,gravity]).all()
                or abs(np.linalg.norm(gravity)-1)>.001 or gravity[2]>=-.92):
            self.last=dict(valid=False,reason='invalid pose or excessive base tilt in preparation')
            return False
        loads = np.asarray(sensor.get('foot_load_n', []), dtype=float)
        if loads.shape == (4,) and np.count_nonzero(loads > 20.) >= 2:
            # Never fall back after a supported-floor check rejects the pose.
            result = super().__call__(q, sensor)
            self.last.update(ground_measured=False, preparation_only=True)
            return result
        # Prepare-only intentionally has no calibrated pressure conversion.
        # Under its explicit level-ground condition, four coplanar standing
        # feet provide a kinematic floor estimate, NOT measured contact/load.
        measured = np.asarray(sensor.get('q', []), dtype=float)
        velocity = np.asarray(sensor.get('qd', []), dtype=float)
        if (measured.shape == (18,) and velocity.shape == (18,) and
                np.isfinite(np.r_[measured, velocity]).all()):
            feet, _, _ = self.legs.evaluate(measured, velocity)
            heights = .032-feet@(-gravity)
            if np.min(heights) > .25 and np.ptp(heights) <= .025:
                result = self._check(q, -gravity, float(np.min(heights)),
                    'four_feet_kinematic_ASSUMED_level_support', floor_min=.03)
                self.last.update(ground_measured=False, preparation_only=True,
                    contact_measured=False,
                    floor_assumption='all four feet on confirmed clear level floor')
                return result
        result=self._check(q,-gravity,0.,'base_origin_upper_bound_ASSUMED_level_floor_below_base',floor_min=.03)
        self.last.update(ground_measured=False,preparation_only=True,
                         base_origin_plane_clearance_m=self.last['floor_lower_bound_m'],
                         floor_assumption='clear level floor below base origin; no raised obstacles')
        return result


class ReferenceUnfoldGuard(AboveBaseClearance):
    """V12-aligned runtime guard for --reference-unfold: enforce attitude, log URDF geometry.

    Mature V12 does not veto on uncalibrated URDF cylinder-vs-link03 clearance
    because the physical 3D-printed gun fixture is not modeled in the URDF and
    passive resting poses (e.g. joint4 ~= -0.4 rad) trigger false link03 hits.
    This guard still enforces finite joint/gravity feedback and upright base
    attitude (gravity_z < -0.92), while logging full URDF clearance telemetry.
    """

    def __init__(self, urdf, names):
        super().__init__(urdf, names)
        self._last_audit_t = None

    def __call__(self, q, sensor):
        q = np.asarray(q, dtype=float)
        gravity = np.asarray(sensor['gravity_b'], dtype=float)
        if (q.shape != (18,) or gravity.shape != (3,) or not np.isfinite(np.r_[q, gravity]).all()
                or abs(np.linalg.norm(gravity) - 1.) > .001 or gravity[2] >= -.92):
            self.last = dict(valid=False, reason='invalid pose or excessive base tilt in reference unfold',
                             geometry_enforced=False, policy='v12_reference_monitor_only')
            return False
        stamp = sensor.get('b2_receipt')
        run_audit = (stamp is None or self._last_audit_t is None
                     or stamp < self._last_audit_t or stamp - self._last_audit_t >= .2)
        if run_audit:
            model_ok = super().__call__(q, sensor)
            self._last_audit_t = stamp
            self.last.update(urdf_model_valid=bool(model_ok), valid=True,
                             geometry_enforced=False, policy='v12_reference_monitor_only')
        else:
            offset = self.last['plane_b'][3] if isinstance(self.last.get('plane_b'), list) and len(self.last['plane_b']) == 4 else 0.
            self.last = dict(self.last, valid=True, plane_b=[*map(float, -gravity), offset],
                             geometry_enforced=False, policy='v12_reference_monitor_only')
        return True
