"""Isolated MuJoCo scene builder and validator for VE1 B2 + ROKAE AR5-5_07R-W4C4A2 (19 DOF).

Preserves all historical VD1-VD22 MuJoCo scenes untouched. Compiles b2_ar5_ve1.urdf
with exact VE1 actuator gains/limits, 1.1 m hollow rod cylinder collider, VE1 TCP site
on ar5_link7, measured front_rgb & rear_d435i cameras, IMU and foot load sensors.
Road geometry is strictly for physical scene rendering and independent offline evaluation;
it is never passed to the visual controller or actor.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from vd1_mujoco_scene import (
    ROAD_HALF_WIDTH_M,
    _add_road,
    _add_tape_road,
    _dae_to_obj,
    _fmt,
    _origin,
    _quat_multiply,
    _values,
    quaternion_from_matrix,
    quaternion_matrix,
)

TRAINING_ROOT = Path('/home/dong/b2_z1_VD2')
VE1_ASSETS_DIR = TRAINING_ROOT / 'source/b2_z1/b2_z1/assets'
VE1_URDF_PATH = VE1_ASSETS_DIR / 'b2_z1/b2_ar5_ve1.urdf'
VE1_MANIFEST_PATH = VE1_ASSETS_DIR / 'b2_z1/b2_ar5_ve1.manifest.json'

VE1_TCP_POS_IN_LINK7 = (-0.10, 0.0, 0.847)
VE1_TCP_QUAT_IN_LINK7 = (0.7071067811865476, 0.0, -0.7071067811865476, 0.0)
VE1_TCP_ROT_IN_LINK7 = quaternion_matrix(VE1_TCP_QUAT_IN_LINK7)
VE1_WORK_DISTANCE_M = 0.95

VE1_ARM_JOINT_NAMES = tuple(f'joint{i}' for i in range(1, 8))
# Exact PhysX articulation order verified against Isaac Lab VE1 training.
VE1_ACTOR_JOINT_NAMES = (
    'FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint',
    'joint1',
    'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
    'joint2',
    'FL_calf_joint', 'FR_calf_joint', 'RL_calf_joint', 'RR_calf_joint',
    'joint3', 'joint4', 'joint5', 'joint6', 'joint7',
)

VE1_DEFAULT_JOINT_POS = {
    'FL_hip_joint': 0.1, 'FR_hip_joint': -0.1, 'RL_hip_joint': 0.1, 'RR_hip_joint': -0.1,
    'FL_thigh_joint': 0.8, 'FR_thigh_joint': 0.8, 'RL_thigh_joint': 1.0, 'RR_thigh_joint': 1.0,
    'FL_calf_joint': -1.5, 'FR_calf_joint': -1.5, 'RL_calf_joint': -1.5, 'RR_calf_joint': -1.5,
    'joint1': 0.0, 'joint2': -0.20, 'joint3': 0.0, 'joint4': 2.02,
    'joint5': 0.0, 'joint6': 0.56, 'joint7': 0.0,
}

# Exact VE1 B2_AR5_VE1_CFG actuator gains and limits (kp, kd, effort_limit, velocity_limit).
VE1_ACTUATOR_SPECS: dict[str, tuple[float, float, float, float]] = {
    **{f'{leg}_hip_joint': (160.0, 5.0, 200.0, 23.0) for leg in ('FL', 'FR', 'RL', 'RR')},
    **{f'{leg}_thigh_joint': (160.0, 5.0, 200.0, 23.0) for leg in ('FL', 'FR', 'RL', 'RR')},
    **{f'{leg}_calf_joint': (160.0, 5.0, 320.0, 14.0) for leg in ('FL', 'FR', 'RL', 'RR')},
    'joint1': (220.0, 12.0, 108.0, 3.0543),
    'joint2': (220.0, 12.0, 108.0, 3.0543),
    'joint3': (500.0, 25.0, 66.0, 4.7124),
    'joint4': (180.0, 10.0, 66.0, 4.7124),
    'joint5': (400.0, 20.0, 35.0, 4.1888),
    'joint6': (140.0, 8.0, 35.0, 4.1888),
    'joint7': (140.0, 8.0, 35.0, 4.1888),
}


def ve1_urdf_manifest() -> dict:
    return json.loads(VE1_MANIFEST_PATH.read_text(encoding='utf-8'))


def ve1_tape_profile(curvature_max: float, seed: int | None = None):
    """Four alternating C2 lateral excursions after a 2 m straight lead-in, up to 1.0 1/m."""
    if not (math.isfinite(curvature_max) and 0.0 <= curvature_max <= 1.0):
        raise ValueError('VE1 road peak curvature must be in [0.0, 1.0] 1/m')
    seed = int(np.random.SeedSequence().entropy) if seed is None else int(seed)
    peaks = np.random.default_rng(seed).uniform(min(0.20, curvature_max), curvature_max, 4)
    x = np.linspace(2.0, 26.0, 4801)
    segment = np.minimum(((x - 2.0) / 6.0).astype(int), 3)
    k = math.pi / 6.0
    # At each segment midpoint y' = 0 and |y''| = 3 * k^2 * A = peak_curvature.
    # Even at curvature = 1.0 1/m, max |y| = 1 / (3 * (pi/6)^2) = 1.216 m << ROAD_HALF_WIDTH_M (3.0 m).
    y = (-1.0) ** segment * peaks[segment] / (3.0 * k * k) * np.sin(k * (x - 2.0 - 6.0 * segment)) ** 3
    y[::1200] = 0.0
    stations = np.vstack(([-2.0, 0.0], np.column_stack((x, y))))
    if float(np.max(np.abs(stations[:, 1]))) >= ROAD_HALF_WIDTH_M - 0.5:
        raise ValueError('Generated tape curve approaches road texture lateral edge')
    return stations, dict(
        seed=str(seed),
        straight_lead_m=2.0,
        segment_x_length_m=6.0,
        peak_abs_curvatures_per_m=peaks.tolist(),
    )


def build_ve1_scene(
    curvature_max: float,
    cache_dir: str | Path,
    *,
    timestep: float = 0.005,
    road_surface: str = 'tape',
    camera_calibration: dict | None = None,
    odometry_sensors: bool = True,
    light_background: bool = True,
    tape_stations=None,
) -> Path:
    """Compile b2_ar5_ve1.urdf into a standalone MuJoCo XML scene in cache_dir."""
    if not (math.isfinite(timestep) and timestep > 0.0):
        raise ValueError('MuJoCo timestep must be positive and finite')
    if road_surface not in ('crack', 'tape'):
        raise ValueError(f'Unknown road surface: {road_surface!r}')
    manifest = ve1_urdf_manifest()
    actual_sha = hashlib.sha256(VE1_URDF_PATH.read_bytes()).hexdigest()
    if actual_sha != manifest['urdf_sha256']:
        raise ValueError('VE1 URDF SHA256 differs from b2_ar5_ve1.manifest.json')
    if camera_calibration is None:
        from vd5_camera_geometry import measured_camera_calibration
        camera_calibration = measured_camera_calibration()

    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    robot = ET.parse(str(VE1_URDF_PATH)).getroot()
    links = {link.get('name'): link for link in robot.findall('link')}
    top_materials = {}
    for mat in robot.findall('material'):
        color = mat.find('color')
        if mat.get('name') and color is not None and color.get('rgba'):
            top_materials[mat.get('name')] = color.get('rgba')
    children: dict[str, list[ET.Element]] = {}
    for joint in robot.findall('joint'):
        children.setdefault(joint.find('parent').get('link'), []).append(joint)

    root = ET.Element('mujoco', model='VE1_B2_ROKAE_AR5_hollow_rod')
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true', fusestatic='false', inertiafromgeom='false')
    ET.SubElement(
        root, 'option', timestep=str(timestep), integrator='implicitfast',
        cone='elliptic', impratio='100', iterations='100',
    )
    ET.SubElement(root, 'statistic', extent='2', center='0 0 .7')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='640', offheight='480')
    ET.SubElement(visual, 'map', znear='.035', zfar='3')
    ET.SubElement(visual, 'quality', shadowsize='0')
    ET.SubElement(visual, 'headlight', ambient='.6 .6 .6', diffuse='.5 .5 .5', specular='0 0 0')
    defaults = ET.SubElement(root, 'default')
    ET.SubElement(defaults, 'joint', damping='0', armature='0', frictionloss='.01')
    ET.SubElement(defaults, 'geom', density='0', mass='0', friction='1 .005 .0001')
    asset = ET.SubElement(root, 'asset')
    if light_background:
        ET.SubElement(
            asset, 'texture', name='viewer_light_background', type='skybox',
            builtin='gradient', rgb1='.78 .81 .85', rgb2='.25 .38 .54', width='32', height='192',
        )
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(
        world, 'light', name='overhead', pos='0 0 10', dir='0 0 -1',
        directional='true', diffuse='.6 .6 .6', ambient='.4 .4 .4', castshadow='false',
    )
    if road_surface == 'tape':
        _add_tape_road(asset, world, curvature_max, cache, tape_stations)
    else:
        _add_road(asset, world, curvature_max)

    mesh_ids: dict[tuple[str, str], str] = {}
    joint_order: list[str] = []

    def _resolve_rgba(element: ET.Element) -> str:
        mat = element.find('material')
        if mat is not None:
            color = mat.find('color')
            if color is not None and color.get('rgba'):
                return color.get('rgba')
            if mat.get('name') in top_materials:
                return top_materials[mat.get('name')]
        return '.65 .65 .65 1'

    def shape(parent: ET.Element, element: ET.Element, collision: bool, name: str):
        geometry = element.find('geometry')
        attributes = {'name': name, **_origin(element), 'mass': '0', 'density': '0'}
        if collision:
            attributes.update(contype='2', conaffinity='1', group='3', rgba='0 0 0 0')
        else:
            attributes.update(contype='0', conaffinity='0', group='2', rgba=_resolve_rgba(element))
        primitive = next(iter(geometry))
        if primitive.tag == 'mesh':
            source = VE1_URDF_PATH.parent / primitive.get('filename')
            scale = primitive.get('scale', '1 1 1')
            key = (str(source), scale)
            if key not in mesh_ids:
                mesh_name = f'robot_mesh_{len(mesh_ids):02d}'
                converted = source
                if source.suffix.lower() == '.dae':
                    converted = cache / (source.stem + '.obj')
                    _dae_to_obj(source, converted)
                ET.SubElement(asset, 'mesh', name=mesh_name, file=str(converted), scale=scale)
                mesh_ids[key] = mesh_name
            attributes.update(type='mesh', mesh=mesh_ids[key])
        elif primitive.tag == 'box':
            attributes.update(type='box', size=_fmt(_values(primitive.get('size')) / 2.0))
        elif primitive.tag == 'cylinder':
            # VE1 uses replace_cylinders_with_capsules=False so cylinders remain exact flat-ended cylinders.
            attributes.update(
                type='cylinder',
                size=_fmt((float(primitive.get('radius')), float(primitive.get('length')) / 2.0)),
            )
        elif primitive.tag == 'sphere':
            attributes.update(type='sphere', size=primitive.get('radius'))
        else:
            raise ValueError('Unsupported URDF geometry: ' + primitive.tag)
        ET.SubElement(parent, 'geom', **attributes)

    def body(parent: ET.Element, link_name: str, incoming: ET.Element | None = None):
        attributes = {'name': link_name}
        attributes.update(_origin(incoming) if incoming is not None else {'pos': '0 0 .56'})
        target = ET.SubElement(parent, 'body', **attributes)
        if incoming is None:
            ET.SubElement(target, 'freejoint', name='floating_base_joint')
        elif incoming.get('type') != 'fixed':
            if incoming.get('type') != 'revolute':
                raise ValueError('Unsupported joint type: ' + str(incoming.get('type')))
            jname = incoming.get('name')
            limits = incoming.find('limit')
            ET.SubElement(
                target, 'joint', name=jname, type='hinge',
                axis=incoming.find('axis').get('xyz'),
                range=limits.get('lower') + ' ' + limits.get('upper'),
            )
            joint_order.append(jname)
        link = links[link_name]
        inertial = link.find('inertial')
        if inertial is not None and float(inertial.find('mass').get('value')) > 0.0:
            tensor = inertial.find('inertia')
            inertia = np.array((
                (float(tensor.get('ixx')), float(tensor.get('ixy')), float(tensor.get('ixz'))),
                (float(tensor.get('ixy')), float(tensor.get('iyy')), float(tensor.get('iyz'))),
                (float(tensor.get('ixz')), float(tensor.get('iyz')), float(tensor.get('izz'))),
            ))
            origin = _origin(inertial)
            rotation = quaternion_matrix(_values(origin['quat']))
            inertia = rotation @ inertia @ rotation.T
            ET.SubElement(
                target, 'inertial', pos=origin['pos'], mass=inertial.find('mass').get('value'),
                fullinertia=_fmt((
                    inertia[0, 0], inertia[1, 1], inertia[2, 2],
                    inertia[0, 1], inertia[0, 2], inertia[1, 2],
                )),
            )
        for index, visual_element in enumerate(link.findall('visual')):
            vname = visual_element.get('name') or f'{link_name}_visual_{index}'
            shape(target, visual_element, False, vname)
        for index, collision in enumerate(link.findall('collision')):
            cname = collision.get('name') or f'{link_name}_collision_{index}'
            shape(target, collision, True, cname)
        if link_name == 'base_link':
            ET.SubElement(target, 'site', name='imu', pos='0 -.02341 .04927', size='.001', rgba='0 0 0 0')
            for cname, cal in camera_calibration.items():
                ros = np.asarray(cal['quaternion_ros_wxyz'], dtype=float)
                ros = ros / np.linalg.norm(ros)
                gl = _quat_multiply(ros, (0.0, 1.0, 0.0, 0.0))
                attrs = dict(name=cname, pos=_fmt(cal['position_b']), quat=_fmt(gl))
                if 'intrinsic_matrix' in cal:
                    width, height = cal['width'], cal['height']
                    attrs.update(
                        sensorsize=_fmt((width, height)),
                        resolution=_fmt((width, height)),
                        focalpixel=_fmt((cal['fx'], cal['fy'])),
                        principalpixel=_fmt((width / 2.0 - cal['cx'], cal['cy'] - height / 2.0)),
                    )
                else:
                    attrs['fovy'] = str(math.degrees(2.0 * math.atan(cal['height'] / (2.0 * cal['fy']))))
                ET.SubElement(target, 'camera', **attrs)
            cam_pos = camera_calibration['rear_d435i']['position_b']
            ET.SubElement(
                target, 'geom', name='rear_camera_housing', type='box',
                pos=_fmt(cam_pos), size='.018 .045 .012', rgba='.1 .1 .12 1',
                group='2', contype='0', conaffinity='0', mass='0',
            )
        if odometry_sensors and link_name in ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'):
            ET.SubElement(
                target, 'site', name=link_name + '_load_site', type='sphere',
                pos='0 0 0', size='.033', rgba='0 0 0 0', group='3',
            )
        if link_name == 'ar5_link7':
            ET.SubElement(
                target, 'site', name='tool_tcp',
                pos=_fmt(VE1_TCP_POS_IN_LINK7),
                quat=_fmt(VE1_TCP_QUAT_IN_LINK7),
                size='.001', rgba='0 0 0 0',
            )
        for joint in children.get(link_name, ()):
            body(target, joint.find('child').get('link'), joint)

    body(world, 'base_link')
    if set(joint_order) != set(VE1_ACTOR_JOINT_NAMES):
        raise ValueError(f'VE1 URDF joints {sorted(joint_order)} != expected 19 joints')

    actuator = ET.SubElement(root, 'actuator')
    sensors = ET.SubElement(root, 'sensor')
    ET.SubElement(sensors, 'gyro', name='imu_gyro', site='imu')
    ET.SubElement(sensors, 'framequat', name='imu_orientation', objtype='site', objname='imu')
    ET.SubElement(sensors, 'accelerometer', name='imu_acceleration', site='imu')
    if odometry_sensors:
        for foot in ('FL', 'FR', 'RL', 'RR'):
            ET.SubElement(sensors, 'touch', name=foot + '_foot_load', site=foot + '_foot_load_site')
    for jname in joint_order:
        kp, kd, effort, _vel = VE1_ACTUATOR_SPECS[jname]
        attrs = dict(
            name=jname + '_motor', joint=jname, forcelimited='true',
            forcerange=f'-{effort:g} {effort:g}', ctrllimited='false',
        )
        if jname in VE1_ARM_JOINT_NAMES:
            ET.SubElement(actuator, 'position', kp=f'{kp:g}', kv=f'{kd:g}', **attrs)
        else:
            ET.SubElement(actuator, 'motor', **attrs)
        ET.SubElement(sensors, 'jointpos', name=jname + '_pos', joint=jname)
        ET.SubElement(sensors, 'jointvel', name=jname + '_vel', joint=jname)

    keyframe = ET.SubElement(root, 'keyframe')
    ET.SubElement(
        keyframe, 'key', name='ve1_default',
        qpos=_fmt([0.0, 0.0, 0.56, 1.0, 0.0, 0.0, 0.0] + [VE1_DEFAULT_JOINT_POS[n] for n in joint_order]),
        ctrl=_fmt([VE1_DEFAULT_JOINT_POS[n] if n in VE1_ARM_JOINT_NAMES else 0.0 for n in joint_order]),
    )
    path = cache / 've1_scene.xml'
    ET.ElementTree(root).write(str(path), encoding='utf-8', xml_declaration=True)
    return path


def validate_ve1_model(model) -> dict:
    """Validate compiled VE1 MuJoCo model mass, ar5_link7 rod inertia, TCP, and 19-DOF layout."""
    import mujoco

    manifest = ve1_urdf_manifest()
    if (model.nq, model.nv, model.nu) != (26, 25, 19):
        raise AssertionError(f'VE1 expects (nq=26, nv=25, nu=19), got {(model.nq, model.nv, model.nu)}')
    link7 = model.body('ar5_link7').id
    rod_info = manifest['end_effector_rod']
    np.testing.assert_allclose(model.body_mass.sum(), manifest['total_mass_kg'], atol=1e-4)
    np.testing.assert_allclose(model.body_mass[link7], rod_info['link7_combined_mass_kg'], atol=1e-5)
    np.testing.assert_allclose(model.body_ipos[link7], rod_info['link7_combined_com_m'], atol=1e-5)
    tcp = model.site('tool_tcp')
    if int(tcp.bodyid) != int(link7):
        raise AssertionError('VE1 tool_tcp site must be attached to ar5_link7')
    np.testing.assert_allclose(tcp.pos, VE1_TCP_POS_IN_LINK7, atol=1e-9)
    np.testing.assert_allclose(quaternion_matrix(tcp.quat), VE1_TCP_ROT_IN_LINK7, atol=1e-8)
    rod_col = model.geom('vd10_hollow_gun_collision')
    if int(rod_col.type) != int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        raise AssertionError('VE1 hollow rod collision must remain a cylinder')
    np.testing.assert_allclose(rod_col.size[:2], [0.028, 0.55], atol=1e-9)
    return dict(
        version='VE1',
        status='passed',
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        total_mass_kg=float(model.body_mass.sum()),
        link7_mass_kg=float(model.body_mass[link7]),
        link7_com_m=model.body_ipos[link7].tolist(),
        tcp_pos_in_link7_m=list(VE1_TCP_POS_IN_LINK7),
        camera_count=int(model.ncam),
    )
