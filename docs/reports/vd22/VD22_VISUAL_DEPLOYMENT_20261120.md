# VD22 Track-Rear-FOV MuJoCo Visual Candidate

## Entry

The simulation-only entry reuses the existing rendered front RGB / rear RGB-D
perception chain and accepts only the VD22 `track-rear-fov` checkpoint contract:

```bash
bash scripts/deploy_vd22_vision.sh
```

It defaults to `model_5000.pt`, RHANet, the MuJoCo viewer, front/rear visual
overlay, and a 2 m straight lead-in. Four alternating 6 m `sin^3` sections
each draw an independent peak absolute curvature uniformly from 0.20–0.50 m⁻¹
by default. Historical runs sampled from a lower bound of 0.10 m⁻¹;
the same seed and cap alone no longer reproduce those roads.
Curvature goes smoothly to zero at joins; after 26 m the road is straight.
Use `--road-seed 42` to repeat a road; the seed and four peaks are saved in
`manifest.json`. `--curvature` overrides the upper bound (below 0.10 all peaks
equal the override; zero gives a straight road). This changes only the scene, never the
visual command or actor input. The default duration is unlimited; close the
viewer or press Ctrl-C to stop. It does not start training, export an actor,
synchronize a board, or use robot I/O. A finite local sample can be run with
`--duration 30`.

## Interface And Caveats

Manual simulation: `bash scripts/deploy_vd22_vision.sh --manual`. Focus the
launching terminal, not the 3D or camera window. Single digit, no Enter.
The simulation clock is paused at the initial prone frame until 0;
this is not a dynamic prone-hold test. Wait for the terminal prompt at each
stage: 0 stands, 1 prepares the rear work pose, 2 enables tracking only while
alignment and visual support are valid, 9 requests braking, stowing and lowering
during tracking. A closed viewer or Ctrl+C aborts the simulation; neither is a
normal lowering request. No fixed tracking duration or hardware I/O.

During rise and standing hold the simulation servo includes static arm gravity
feedforward, faded out in the first 2 s of arm preparation. No policy gains or
hardware controls changed. In the nominal get-up replay the base-relative TCP
vertical peak-to-peak decreased from 467 to 75 mm; this is not zero vibration.
Repeat with `scripts/diagnostics/review_vd22_rise.py <vd13_scene.xml>` in the
MuJoCo Python environment.

Optional **MuJoCo-only** lifecycle rehearsal: `bash scripts/deploy_vd22_vision.sh --lifecycle --duration 1.6 --road-seed 42`.
Duration counts tracking only. After standing, fixed-stance encoder IK approaches
the rear visual working pose with a 12 mm upward approach offset. No actor runs
until five distinct supported frames satisfy 20 mm position and 0.08 rad
orientation tolerance with a quiet arm. If occluded, a current contributing fit
must agree within 20 mm with the initially directly seen stationary point in
sensor-local odometry. Held commands cannot release the gate. The base command
ramps from zero after handover. On normal timeout (or a
single Ctrl+C during tracking with viewer open) the runner requests braking,
stand recovery, arm stow and lowering on the same free base. Closing the viewer
or a guard failure aborts; it does not certify or trigger a safe hardware stop.
The separate lifecycle.json records phase clearance minima at 200 Hz. Clearance
during tracking is recorded even below 3 mm (`near_floor_samples` at 200 Hz).
Tracking stops at zero or negative floor clearance. Other phases still stop below
3 mm; all phases still stop below 5 mm to the robot or on nonfinite distances.
VD22 visual deployment requests 8 mm of tube-rim clearance; the training target
remains 5 mm. Floor checks use measured simulation geometry, not the target.
On the same road seed as the previous 9.54 s tracking stop, trial
`vision_20261120_182507_j3nhep_4` completed 15 s of tracking (minimum 4.54 mm).
Braking then reached 2.48 mm and aborted before stow. This is not a lifecycle pass.
The older trials below used the previous 5 mm floor threshold.

VD22 simulation now eases leg targets during the rise and brings stance gains
in during the rise. On stop it eases the 80 mm tool lift and transfers the
last limited leg torque command to stance control. Stance references are
recomputed from entry encoders and instantaneous stiffness throughout the ramp;
entry damping compensation fades out. Hardware code and the actor are unchanged.
`transition_motion.csv` logs base pitch and base-relative TCP position at
200 Hz for the rise, settling, standing, braking and return to stand.
In one same-road 15 s before/after comparison, pitch peak-to-peak in degrees
was 3.70/0.28 during stand settling, 2.14/1.49 during braking, and 3.64/2.90
during return to stand. During the rise itself the base-relative vertical TCP
range increased (26/63 mm); a position range is not a vibration RMS.
Asynchronous vision means these are not identical-state braking replays.

VD22 leg/IMU transport: after a two-foot anchor, when at least two feet carry
load but only one agrees with predicted body velocity, use a bounded
complementary correction from that one foot. It does not reset the 50 ms
deadline or lower either measurement threshold. Diagnostics distinguish
partial updates from inertial-only prediction. Raw-input replay of
`vision_20261120_191631_k9v0j_d6` reproduced the old timeout at 22.815 s
and recovered two consistent feet with the correction. Full local lifecycle
checks are under `outputs/vd22_partial_support/`; this is not hardware validation.

For the later stance handoff review, `stop_support.csv` contains four load
sensors and twelve actual leg actuator forces at 200 Hz. Run
`python scripts/diagnostics/review_vd22_stop_support.py RUN_DIRECTORY ...`.
Same road and 13.88 s tracking duration: original manual return pitch range
3.43°, instrumented baseline 4.28°, revised handoff 0.61°. Front/rear summed
load ranges in the latter two runs were 377/395 N and 46/47 N. A separate
14.1 s stop reached the 3 mm clearance guard during braking, *before* handoff.

Braking also corrects the lift from encoder FK and IMU-estimated vertical
displacement/velocity relative to the base (not absolute floor clearance).
The upward speed command is limited to 0.22 m/s with a 2 m/s² slew limit.
On the road of the 20.3 s manual stop (`vision_20261120_185437_itqcs8rk`),
timed stops at 19.9, 20.3 and 20.5 s all reached idle, with minimum braking
floor clearances of 7.19, 4.30 and 10.65 mm respectively. The 3 mm braking
guard is unchanged. Samples: `outputs/vd22_brake_feedback/`.

During a leg/IMU visual stop, the current runner also transports the last
accepted rear depth plane from its original capture pose into the current
base frame using sensor odometry. Encoder FK gives the finite cylinder's
lowest rim relative to this plane. An 80 ms closing-speed preview adds a
rate-limited upward correction below a 25 mm departure margin; this is not a
new tracking height or a stop threshold. An expired plane is not refreshed:
braking continues with the encoder/IMU lift and independent geometry guards.
The controller estimate in `brake_rim_feedback` is not the 200 Hz ground
distance recorded by the MuJoCo lifecycle guard.

Before the rear preposition gate, the 1.6 s seed-42 trial vision_20261120_153901_hdlrbkkp reached idle; an 8 s
request was rejected after 2 s at 4.99 mm floor clearance. Road seed does not
fix asynchronous visual inference timing. With the gate, vision_20261120_154820_e370kcnj
handed over at 17.1 mm position error (occlusion estimate; anchor difference
4.5 mm), then stopped on the braking clearance guard at 4.79 mm. No hardware release.

The image controller supplies the same command-shaped actor fields as training:
three base-velocity values and a seven-value base-frame TCP pose. Proprioception
and previous action fill the remaining 60 observation values; the actor returns
18 joint-position actions. Rear work distance is 0.95 m and requested forward
speed is fixed at the trained 0.20 m/s.

This is interface-compatible deployment, not exact sensor-simulation parity.
The rendered road uses a bounded MuJoCo curve; the rear deployment controller
uses measured pixel/depth paths, robust fitting and bounded path memory, while
training used its measured-D435i visible-arc geometry. Camera timing, scene
rendering, detector latency and sensor-local motion compensation also differ.
The candidate therefore remains simulation-only and is not approved for a
robot.

## Smoke Results

The full 30-second headless RHANet sample completed with 6,000 physics steps,
1,500 actor steps, 333 distinct accepted paired camera measurements, no
automatic resets, no latched geometry violation and no terminal event. The run
is at `outputs/vd22_vision_trial/vision_20261120_141229_jzm5d9jl/`.

The single sample is not a pass for gait quality: scored valid landings included
14 repeats out of 152, and 24% of right-rear peak clearances were below 25 mm.
The minimum conservative geometry lower bound was 23.1 mm. These are follow-up
items before treating this candidate as acceptable; the run only establishes
that the existing image-to-command-to-actor path executes end to end.

## 2026-11-21：停车承重姿态判定（仅 MuJoCo）

手动样本 `vision_20261121_133651_k7zk7vqq` 在 44.24 s 请求停车，制动已完成，
回站时旧逻辑把右后髋编码器读数 −0.138 rad 与承重电机参考 +0.014 rad 比较后拒绝收臂。
制动末帧的该关节力矩为 70.325 Nm，站立刚度为 450 Nm/rad。由日志中的舍入值反算，
交接姿态约为 −0.142 rad，末态与交接姿态只差约 0.004 rad。

现用制动交接时冻结的实测腿姿态检查回站，电机参考仍保留承重偏置。
0.15 rad 姿态容差、连续静稳检查、超时和枪管净空保护均未放宽。
同一道路种子分别在 44.06 / 44.24 / 44.42 s 停车，均通过双相机全流程并返回 idle。
三次制动至站稳均为 1.82 仿真秒，制动最小离地分别为 11.62 / 7.21 / 3.28 mm。
第三次接近 3 mm 门限，不代表所有相位均有充足裕量。
日志目录：`outputs/vd22_loaded_return/`。异步视觉使同一道路和停车时刻不等同于逐帧复现。
