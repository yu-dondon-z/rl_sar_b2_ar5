"""Build a new relocatable VD22 commissioning directory; never opens transports."""
import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = ROOT/'scripts'
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS/'vision')]
import vd22_visual_contract as vd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(dest, trace):
    evidence = json.loads((trace/'manifest.json').read_text())
    checkpoint = vd.DEFAULT_CHECKPOINT
    if digest(checkpoint) != evidence['checkpoint_sha256'] or digest(checkpoint) != '9f087690e4f2ddb158f840879aa458fe523828315393c8c47dfe05fdabb4cb62':
        raise ValueError('checkpoint differs from reviewed model_5000')
    cp = torch.load(checkpoint, map_location='cpu', weights_only=False)
    saved = vd.load_yaml(checkpoint.parent/'params/env.yaml')
    profile = vd.load_pure_module('vd22_export_contract', vd.ASSETS/'vd12_contract.py').geometry_profile(vd.URDF)
    vd.validate_checkpoint(cp, vd.load_yaml(checkpoint.parent/'params/agent.yaml'), saved, profile)
    vd.validate_saved_settings(saved)
    detector = Path(evidence['detector_checkpoint'])
    if digest(vd.URDF) != vd.URDF_SHA256 or digest(detector) != evidence['detector_sha256']:
        raise ValueError('model or detector identity mismatch')
    dest.mkdir(parents=True, exist_ok=False)

    def copy(source, name):
        target = dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
        else:
            shutil.copy2(source,target)

    actor = torch.nn.Sequential(torch.nn.Linear(70,512),torch.nn.ELU(),torch.nn.Linear(512,256),
        torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,18)).eval()
    actor.load_state_dict({k[6:]:v for k,v in cp['model_state_dict'].items() if k.startswith('actor.')})
    torch.jit.script(actor).save(str(dest/'policy.pt'))
    copy(detector,'rhanet.pth')
    copy(vd.URDF,'model/robot.urdf')
    for visual in ET.parse(vd.URDF).findall(".//link[@name='link06']/visual/geometry/mesh"):
        name = visual.get('filename')
        if 'gun' in name:
            copy(vd.URDF.parent/name, Path('model')/name)
    for name in ('vd1_visual_front vd1_visual_rear vd5_rear_centerline vd5_gun_mask '
                 'vd12_gun_mask vd12_visual_rear vd14_visual_rear vd5_mujoco_control '
                 'vd5_visual_control vd12_visual_control vd5_rear_path_memory '
                 'vd14_motion_compensation vd1_front_path_estimator run_vd1_dual_camera_bridge').split():
        copy(SCRIPTS/(name+'.py'),'python/'+name+'.py')
    for name in ('dual_camera_perception.py','vd1_control.py','run_dual_camera_bridge.py','rhacracknet'):
        copy(SCRIPTS/'vision'/name,'python/vision/'+name)
    legacy = HERE.parent/'vd2_real'
    for name in ('native','CMakeLists.txt','build_board.sh','requirements.txt'):
        copy(legacy/name,name)
    copy(HERE/'b2_readback.cpp','native/b2_readback.cpp')
    copy(HERE/'z1_jog.cpp','native/z1_jog.cpp')
    copy(HERE/'build_z1_jog.cmake','build_z1_jog.cmake')
    with (dest/'CMakeLists.txt').open('a') as cmake:
        cmake.write('\nadd_executable(b2_readback native/b2_readback.cpp)\n'
                    'target_link_libraries(b2_readback PRIVATE unitree_sdk2 Threads::Threads)\n'
                    'set_target_properties(b2_readback PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")\n')
        cmake.write('include(build_z1_jog.cmake)\n')
    for name in ('cameras','native_io','feedback','realsense_geometry','visual_preview','realtime_segmenter','control'):
        copy(legacy/'python'/(name+'.py'),'python/'+name+'.py')
    vendor = ROOT/'src/rl_sar/library/thirdparty'
    copy(vendor/'robot_sdk/unitree/unitree_sdk2','thirdparty/unitree_sdk2')
    for name in ('include','lib/libZ1_SDK_aarch64.so','lib/libZ1_SDK_x86_64.so','LICENSE'):
        if (vendor/'z1_sdk'/name).exists():
            copy(vendor/'z1_sdk'/name,'thirdparty/z1_sdk/'+name)
    copy(HERE/'rear_d435i.yaml','config/rear_d435i.yaml')
    copy(HERE/'b2_pc4.json','config/b2_pc4.json')
    for name in ('test_vd22_arm_preparation.py','test_vd22_live_control.py','test_vd22_vision_timing.py','test_vd22_prepare_only.py','test_vd22_gravity_feedforward.py','test_vd22_sdk_joint_gate.py','test_vd22_sdk_preparation.py','test_vd22_sdk_controller_copy.py'):
        copy(ROOT/'tests'/name,'tests/'+name)
    copy(ROOT/'patches/va15_tcp_priority_v256_20261028/config/b2_builtin_front_camera.yaml','config/front_rgb.yaml')
    for name in ('sdk_joint_gate.py','sdk_preparation.py','prepare_sdk_controller.py','sdk_acquisition.py'):
        copy(HERE/name,name)
    for name in ('board.py','vision_timing.py','gravity_feedforward.py','read_supported_start.py','takeover_evidence.py','check_z1_model.cpp','build_model_check.sh','arm_preparation.py','run_real.py','live_control.py','live_geometry.py','live_vision.py','live_input.py','camera_check.py','camera_layers.py','lifecycle.py','replay_keys.py','actuator_review.py','tool_reference.py','static_workpoint.py','front_geometry.py','cropped_thinning.py','Z1_JOG.md','README.md'):
        copy(HERE/name,name)
    cfg = dict(checkpoint=checkpoint.name,checkpoint_sha256=digest(checkpoint),
        joint_names=list(vd.shared.EXPECTED_JOINT_NAMES),default_q=vd.shared.default_position().tolist(),
        tcp_position=np.asarray(vd.TCP_POSITION).tolist(),tcp_rotation=np.asarray(vd.TCP_ROTATION).tolist(),
        mask_clip_m=evidence['render_near_plane_m'],motion_enabled=False,
        live_entry_available=True,hardware_qualified=False,
        front_nominal_base_height_m=.55,front_base_height_quality='nominal_model_assumption_not_field_calibrated')
    (dest/'profile.json').write_text(json.dumps(cfg,indent=2))
    rows=[]
    (dest/'fixture').mkdir()
    with gzip.open(trace/'actor_50hz.jsonl.gz','rt') as file, gzip.open(dest/'fixture/actor_targets.jsonl.gz','wt') as targets:
        for i,line in enumerate(file):
            row=json.loads(line)
            targets.write(json.dumps(row['joint_target18_rad'],allow_nan=False)+'\n')
            if i%100==0: rows.append(row)
    np.savez(dest/'golden.npz',**{key:np.array([r[key] for r in rows]) for key in
        ('observation','action','joint_target18_rad')})
    for stream in ('front','rear'):
        meta = json.loads((trace/stream/'latest_frame.json').read_text())
        for key in ('rgb_file','depth_file'):
            if meta.get(key):copy(trace/stream/meta[key],'fixture/'+stream+'/'+meta[key])
        copy(trace/stream/'latest_frame.json','fixture/'+stream+'/latest_frame.json')
    copy(trace/'latest_dual_trajectory.json','fixture/expected.json')
    copy(trace/'lifecycle.json','fixture/lifecycle.json')
    ts=meta['capture_sim_time_s']
    with (trace/'sensor_motion_200hz.jsonl').open() as log:
        samples=[r for line in log for r in (json.loads(line),)
                 if r.get('kind')=='sensors' and ts-.008 <= r['time_s'] <= ts+.02]
    (dest/'fixture/motion.json').write_text(json.dumps(samples))
    (dest/'sha256.json').write_text(json.dumps({str(p.relative_to(dest)):digest(p)
        for p in sorted(dest.rglob('*')) if p.is_file()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--trace',type=Path,default=ROOT/'outputs/vd22_loaded_return_manual/vision_20261121_134440_0atcpapf')
    a=p.parse_args()
    build(a.destination,a.trace)
