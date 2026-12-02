# B2＋Z1：训练到实机部署目录与当前进度

更新日期：2026-11-24。本文汇总当前代码入口、策略、成熟程序与实机进度。
最新现场依据：板载 `vd22_v12_geometry_r4_final_20261123/live_bjmfmz1d`。

## 1. 目前结论

- 当前集成策略为 **VD22第三阶段 track-rear-fov，model_5000.pt**。
- Isaac Lab训练与MuJoCo双视觉链路已有代码、模型及历史评估；不等于整套实机验收通过。
- 实机最新r4：**B2起立、两段展臂、到达VD22抬高准备位均完成**。
- 按9回收时，返回成熟版展开位的途中，第二轴未到目标并出现较高反馈力矩，随后厂家报告绕组过热并退出LOWCMD。
- **完整收臂／趴下尚未完成；当前实机视觉跟踪与RL行走未在这次验证中启用。**
- 下一项工作是回收轨迹与末端高负载保持问题，不应继续把已经完成的展臂当成失败，也不应直接放宽热保护。

## 2. 文件夹地图

以下路径除“板载”外均位于开发电脑 `/home/dong`。

| 文件夹 | 用途与状态 |
| --- | --- |
| `/home/dong/b2_z1_VD2` | **当前实际训练源码仓**。目录名VD2是历史名称，内含VD22等后续版本 |
| `/home/dong/b2_z1_VD2/source/b2_z1/b2_z1` | 环境、奖励、命令、机器人资产、PPO／AMP实现 |
| `/home/dong/b2_z1_VD2/scripts` | 训练、Play、阶段诊断及自动课程入口 |
| `/home/dong/b2_z1_VD2/logs/rsl_rl` | 训练运行、检查点、TensorBoard与保存的params配置 |
| `/home/dong/b2_z1_VD2/outputs` | 课程判定、评估与回放结果，不是训练源码 |
| `/home/dong/b2_z1_VD2/docs` | 训练设计、课程与前后跟踪说明 |
| `/home/dong/rl_sar_b2_z1` | **当前MuJoCo与VD22实机集成源码仓** |
| `/home/dong/rl_sar_b2_z1/scripts` | MuJoCo回放、双视觉、命令转换、生命周期和诊断 |
| `/home/dong/rl_sar_b2_z1/deployment/vd22_real` | 当前板载Python流程、视觉、几何、展收臂和打包源码 |
| `/home/dong/rl_sar_b2_z1/deployment/vd2_real` | 当前仍被VD22复用的原生B2／Z1通信、SDK、构建与底层控制；不能因VD2命名当作废代码 |
| `/home/dong/rl_sar_b2_z1/tests` | 离线控制、几何、命令、视觉回归检查 |
| `/home/dong/rl_sar_b2_z1/outputs` | 仿真日志、比较数据、独立板载候选包；包是源码某一时刻的快照 |
| `/home/dong/rl_sar_b2_z1/docs/reports/vd22` | VD22部署与故障报告，本文为当前总览入口 |
| `/home/dong/b2_z1_v12_turn_follow_20261123` | **用户提供的成熟可用参考程序**。单独保留，不在其目录直接修改VD22 |
| `/home/dong/b2_z1` | 历史代码与交接文档位置，不能误当当前训练根目录 |
| `/home/dong/rl_sar_b2_z1_old`、`/home/dong/rl_sar` | 历史目录，当前入口不指向它们；未在本次逐项审计，不删除 |

主链路：`训练仓 → 检查点及params → MuJoCo适配／双视觉 → VD22板载打包 → B2 PC4运行`。
成熟V12作为旁路参考，提供已成功的展臂控制方式和轨迹证据，不自动替换VD22训练策略。

## 3. 训练与策略

训练入口：

- `scripts/train_vd22.sh`、`scripts/play_vd22.sh`
- `scripts/rsl_rl/train.py`
- `scripts/auto_vd22_arm.py`：自动动臂课程
- `source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_z1_vd22_env_cfg.py`
- 同目录 `mdp/commands/vd22_staged_command.py`、`vd22_rear_command.py`、`vd22_rear_geometry.py`
- `source/b2_z1/b2_z1/rsl_rl/networks/amp_discriminator.py`

课程按步态、动臂、前后联合跟踪三个阶段组织。当前部署契约指向第三阶段100%联合跟踪，
后方采用D435i几何可见性约束生成命令；训练里的几何模拟视觉不等于真实图像分割。

当前集成检查点的绝对路径：

```text
/home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd22_staged_amp/
2026-11-20_11-02-00_vd22_track_rear_fov_from_mid25_999/model_5000.pt
```

上面两行合为一个路径。同运行目录的 `params/env.yaml`、`params/agent.yaml` 是保存配置依据，
不能仅凭当前源码推断该检查点训练时的设置。

策略输入70维、输出18维（12腿部＋6机械臂）；输出经缩放等处理形成关节位置目标。
当前展收臂是独立LOWCMD位置流程，**并非RL actor直接执行展开**。

主要训练说明：

- [三阶段课程](../../../../b2_z1_VD2/docs/VD22_STAGED_CURRICULUM_20261118.md)
- [动臂奖励精简](../../../../b2_z1_VD2/docs/VD22_ARM_REWARD_LITE_20261119.md)
- [前后跟踪逻辑](../../../../b2_z1_VD2/docs/VD22_FRONT_REAR_TRACKING_REVIEW.md)
- [VD23参考设计](../../../../b2_z1_VD2/docs/VD23_TASK_PRIORITY_REFERENCE_20261119.md)：参考文档名称不代表当前部署已经切换VD23。

## 4. MuJoCo与视觉入口

相对于 `/home/dong/rl_sar_b2_z1`：

| 文件 | 作用 |
| --- | --- |
| `scripts/deploy_vd22_vision.sh`、`scripts/deploy_vd22_vision.py` | MuJoCo双相机完整链路，不是实机启动命令 |
| `scripts/play_vd22_mujoco_gait.sh`、`scripts/play_vd22_mujoco_gait.py` | 步态／命令诊断回放，不能替代双视觉验收 |
| `scripts/vd22_visual_contract.py` | 当前model_5000、阶段／速度／相机命令等部署契约 |
| `scripts/vd22_mujoco_gait.py`、`scripts/vd13_mujoco_contract.py` | 复用的mount75模型适配；VD13名称指安装模型版本 |
| `scripts/vd22_lifecycle.py`、`scripts/vd22_terminal_keys.py` | 仿真起立、送枪、停止／收臂及按键流程 |

当前长枪模型：外径56 mm、内径52 mm、长度1100 mm、质量2.93 kg；使用mount75安装。
轴向夹持偏移、上方100 mm偏移和TCP以训练资产及打包URDF为准，打印件本身未完整建模。
准备姿态的净空计算是模型估计，不是实测枪体与地面间距。

## 5. 成熟程序：哪些内容可以复用

目录：`/home/dong/b2_z1_v12_turn_follow_20261123`。

| 路径 | 内容 |
| --- | --- |
| `README_CN.md`、`DEPLOYMENT_CN.md`、`run_follow.sh` | 原程序说明与入口 |
| `deployment_v12/run.py` | 原实机状态机 |
| `deployment_v12/timed_preparation.py` | 六秒协调展开、实测到位判断 |
| `deployment_v12/unfold_coordinated_6s_candidate.json` | 原始展开终点与中途偏置 |
| `deployment_v12/native/z1_owner.cpp` | Z1通信和控制所有者 |
| `deployment_v12/native/z1_reference_control.hpp`、`z1_hybrid_drive.hpp` | 增益渐入、目标领先限幅、位置控制及后续切换 |
| `provenance`、`SDK_UNFOLD_PROVENANCE.json`、`runs`、`results` | 来源与历史运行证据 |

已核对的成功运行标识：`1207d33644ce4f8cb7369faee51a252e`。
本地比较日志：`outputs/vd22_v12_success_compare_20261123/v12_control.jsonl`。
该记录有PREPARING→READY→FOLLOW，最后人工停车；不是只有离线测试。

复用要点：LOWCMD位置控制；5秒渐入至SDK KP `[10,15,15,10,7.5,5]`、KW全1000；
展开dq和tau前馈为0；目标领先量分轴限制；参考变化上限0.8 rad/s。
这些SDK增益不是直接的物理PD单位，位置模式也不代表已经实现33 N·m输出硬限幅。

原展开终点：`[0,2.372396,-1.490672,0.267450,0,0] rad`。
当前VD22首段终点第四轴改为0.107450 rad以抬高枪体；协调中段第四轴偏置
由-0.35改为-0.32 rad避让link03。其余肩肘协调沿用原思路。
VD22额外加入第二段到抬高位和回收流程；成熟版成功不能覆盖这些新增路径。
成熟程序后续纯力矩跟踪切换**没有随展臂移植自动接入当前prepare-only流程**。

## 6. 实机运行位置与关键源码

最终运行在 **B2板载PC4**，不是Z1板载：

- 主机：`unitree-b2-pc4`，用户`unitree`，有线地址`192.168.123.164`，B2接口`eth0`。
- Python：`/usr/bin/python3`；已有NumPy/SciPy版本警告，最近离线检查仍通过，不把警告本身等同运动故障。
- Z1 SDK客户端在PC4，通过本机控制器通信；配置地址127.0.0.1，控制器端口8071，客户端端口8072。
- `prepare_sdk_controller.py`准备隔离控制器配置，`run_real.py`组织启动；不能同时运行多个Z1控制客户端。

关键源码：

| 文件 | 职责 |
| --- | --- |
| `deployment/vd22_real/run_real.py` | 按键、反馈、故障、相机及运行日志 |
| `deployment/vd22_real/live_control.py` | 起立／展开／回收／趴下状态机 |
| `deployment/vd22_real/arm_preparation.py` | 两段参考路径、实测起点、到位条件 |
| `deployment/vd22_real/live_geometry.py` | URDF几何净空与地面估计；非实测接触 |
| `deployment/vd22_real/live_vision.py`、`board.py`、`camera_check.py` | 板载视觉与离线／相机检查 |
| `deployment/vd22_real/package.py` | 生成独立可搬移候选包、policy.pt、模型、清单 |
| `deployment/vd2_real/native/io.cpp`、`reference_unfold.h` | B2／Z1单写入者、LOWCMD、限幅与故障处理 |
| `deployment/vd2_real/native/reply_paced_udp.h` | Z1回复节拍通信 |

`policy.pt`是板载导出策略，`model_5000.pt`是训练检查点；两者不要混用。

## 7. 板载候选沿革

下表板载路径均位于 `/home/unitree/`，本地对应快照在部署仓 `outputs/`。
旧目录、日志与模型全部保留；最新不等于已完成全流程验收。

| 候选目录 | 用途／结果 |
| --- | --- |
| `vd22_sdk_*_20261123` | 握手、健康字段、退出、起趴、慢速展臂等历史诊断候选，不作为当前首选 |
| `vd22_v12_startcapture_20261123` | V12 LOWCMD移植、起点捕获；曾被机身原点假定平面净空挡住 |
| `vd22_v12_twostage_20261123` | 两段展开首版；实际站姿较低，路径地面预检拒绝 |
| `vd22_v12_twostage_r2_20261123` | 抬高第一段终点；link03盒包络预检拒绝 |
| `vd22_v12_alignment_r3_20261123` | 实测展开起点、0.12 rad到位、取消实时全路径预检；碰撞几何尚未修正 |
| **`vd22_v12_geometry_r4_final_20261123`** | **当前已同步并实际试跑版本**：圆柱几何下界、中段0.03 rad微调；两段展开完成，回收故障 |

注意：本地 `outputs/vd22_v12_geometry_r4_20261123` 是中间打包结果，当前应识别带
`_final_` 的目录。r4包937个文件清单校验一致；本地54项测试、板载离线及7项原生测试通过。
这些软件检查不能替代下一节的现场结果。

## 8. 最新现场路径与故障（2026-11-24汇总）

证据目录：
`/home/unitree/vd22_v12_geometry_r4_final_20261123/live_bjmfmz1d/`
重点文件：`control.jsonl`、`z1_controller.log`。以下时间是日志单调时钟，不是墙钟。

| 阶段 | 参考目标／时间 | 现场结果 |
| --- | --- | --- |
| 0起立 | 臂保持捕获姿态；LOWCMD渐入后B2起立 | 完成 |
| 1展开第一段 | 1065.921开始，约6秒至`[0,2.372396,-1.490672,0.107450,0,0]` | 通过0.12 rad到位条件，不表示零误差 |
| 展开第二段 | 约16.36秒至`[0,1.5,-1.5,0.55,0,0]` | 1088.281进入`staging_hold`，两段总计约22.36秒 |
| 9回收第一段 | 1088.861开始，由VD22抬高位返回第一段终点 | 失败 |
| 回收第二段／趴下 | 第一段终点→最初收拢姿态→B2趴下 | 未执行 |

进入抬高保持时实际角约`[-0.0134,1.5722,-1.4648,0.5675,-0.0014,-0.0134] rad`，
六轴错误为0。此位置是**准备位**，不是后相机对准的贴地焊缝工作点。

回收约16秒时第二轴实际约2.212 rad、目标2.372 rad，相差约0.160 rad（9.2°），
反馈力矩读数约51.5 N·m并持续数秒。1107.141时：

- `z1_error=[0,4,0,0,0,0]`，`native_fault=7`，`z1_mode=PASSIVE`。
- 厂家日志报告 `Motor 1 windings overheat`。该编号应结合SDK映射识别；这里的证据是第二个反馈槽，不能与此前`[0,0,0,4,0,0]`混为同一次故障。
- 当时几何检查通过；首因不是碰撞保护。普通UDP等待警告不是此次已证实首因。
- 51.5是SDK反馈读数，不是本程序命令限幅值，也不能未经校准直接当作实际力矩上限。
- 后续PASSIVE读到的低力矩不能用来否定报警前的高负载记录。

当前回收设计先回到成熟展开终点，再开始收拢。它在到位误差与静稳条件不满足时仍保持目标，
使该回程末端成为持续用力的位置。已确认此时未到位／高反馈力矩／厂家报警；具体受力或机械原因
仍需结合轨迹分析，不能仅凭日志断言纯动态峰值或纯静态重力。

## 9. 下一步与操作边界

1. 保留本次已完成的展开证据，优先修回收肩、肘、腕协调和中间停留条件，避免继续顶着未到位目标等待。
2. 不以继续降速、延长超时、取消热保护代替回程修正；LOWCMD位置模式的参考限速不等于力矩限幅。
3. 完成回收后再接后方视觉工作点对齐，之后才是实机策略跟踪；本次prepare-only没有加载actor执行运动或启用相机。
4. 当前按键：0起立；1两段展开；到位后9收臂再趴下，运动中9仅停止保持；2禁用。
   Ctrl+C按用户要求释放控制退出，可能失去支撑力，并非物理急停或保证保持。

不建议为复现已知回收故障原样反复试跑r4。当前文档是进度交接，不是完整实机发布批准。

## 10. 后续阅读顺序

1. 本文：目录、版本与最新故障。
2. [V12移植及几何修正](VD22_V12_UNFOLD_PORT_20261123.md)。
3. [SDK展开历史](VD22_SDK_UNFOLD_20261123.md)：含多个旧候选，不要把旧阻塞当作当前状态。
4. [控制与热保护](VD22_CONTROL_AND_THERMAL_NOTE_20261122.md)、[重力前馈历史](VD22_GRAVITY_FEEDFORWARD_20261123.md)。
5. [部署待办历史](VD22_REAL_DEPLOYMENT_TODO_20261122.md)：若与本文冲突，以最新现场证据为准。

截至本次汇总未改训练、策略、控制代码或板载程序，未启动机器人运动。
