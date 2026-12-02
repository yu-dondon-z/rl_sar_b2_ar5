# rl_sar_b2_ar5

[![Ubuntu 20.04/22.04](https://img.shields.io/badge/Ubuntu-20.04/22.04-blue.svg?logo=ubuntu)](https://ubuntu.com/)
[![Python 3.8-3.12](https://img.shields.io/badge/Python-3.8--3.12-blue.svg?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-TorchScript-ee4c2c.svg?logo=pytorch)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2.7-orange.svg?logo=mujoco)](https://mujoco.org/)
[![ROS / ROS2](https://img.shields.io/badge/ROS-Noetic%20%7C%20Foxy%20%7C%20Humble-brightgreen.svg?logo=ros)](https://www.ros.org/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg?logo=apache)](https://opensource.org/license/apache-2-0)

[English document](README_EN.md)

本仓库基于 [rl_sar](https://github.com/fan-ziqi/rl_sar) 构建，面向四足+机械臂全身强化学习视觉焊缝跟踪任务的仿真验证与实物部署，主要覆盖 **Unitree B2 + 珞石 ROKAE AR5（19 DOF）**（`VF3` / `VF2` / `VE1`）与 **Unitree B2 + Unitree Z1（18 DOF）**（`VD22`），同时保留了 `rl_sar` 原有的多机型 C++ 仿真与实机运行框架。

> 支持 **Unitree B2 + ROKAE AR5（19 DOF）** 腿臂解耦 `74 → 19` 水平系 `H` 点到直线 P+I 闭环跟踪（`VF3` / `VF2`）
>
> 支持 **Unitree B2 + Unitree Z1（18 DOF）** B2 PC4 板载双相机视觉行走部署（`VD22`）
>
> 支持 **纯视觉双相机闭环**（前 RGB + 后 Intel RealSense D435i RGB-D + `RHANet` 分割 + 编码器正运动学枪体自遮挡抠图 + 足端/IMU 局部运动补偿）
>
> 支持 **全流程状态机**（`趴姿 → 起立 → 展臂 → 后视对准 → 视觉跟踪 → 制动回站 → 收臂 → 趴下`）的 MuJoCo 验证与板载运行
>
> 支持 **独立 TorchScript（`policy.pt`）**、**纯 CMake 实机编译**、**ROS-Noetic / ROS2-Foxy/Humble**、**MuJoCo** 与 **Gazebo**

## 支持列表

| 机器人与策略 | 控制架构 / 接口 | MuJoCo 纯视觉 | TorchScript 导出模型 | 实机部署 |
| --- | --- | :---: | :---: | :---: |
| **Unitree B2 + ROKAE AR5（`b2_ar5_vf3`）** | 腿臂解耦 `腿 66→12` / `臂 74→7` 水平系 `H` P+I 闭环（锁定 `joint3/joint5`） | ✅ | ✅（`policy/b2_ar5_vf3/policy.pt`） | ⚪（上机清单就绪） |
| **Unitree B2 + ROKAE AR5（`b2_ar5_vf2`）** | 单网络 `74→19` 水平系 `H` P+I 闭环（锁定 `joint3/joint5`） | ✅ | ✅（`policy/b2_ar5_vf2/policy.pt`） | ⚪ |
| **Unitree B2 + ROKAE AR5（`ve1`）** | `73→19` 开环末端位姿指令（锁定 `joint3/joint5`） | ✅ | — | ⚪ |
| **Unitree B2 + Unitree Z1（`vd22`）** | `70→18` 双相机视觉行走（`deployment/vd22_real`） | ✅ | ✅（由 `package.py` 打包导出） | ✅（B2 PC4 实机联调） |
| **继承自 `rl_sar` 的机型**（`b2`、`b2w`、`go2`、`go2w`、`g1`、`a1`、`lite3`、`d1`、`l4w4`、`gr1t1/t2`、`tita`） | `rl_sar` C++ 运动 / 舞蹈策略（`policy/*`） | ✅ / — | ✅ | ✅ / ⚪ |

### B2 + AR5 `VF3` 闭环实测指标（来源：`policy/b2_ar5_vf3/profile.json`）

| 评估场景 | 横向误差 `p50 / p95` | 高度误差 `p50 / p95` | 机身 Z 峰峰值 | 焊枪接触力峰值 | 存活率 |
| --- | :---: | :---: | :---: | :---: | :---: |
| Isaac Sim 200 Hz（`seam` / `seam +40 mm 偏置`） | `1.5 / 4.0 mm` · `1.5 / 4.2 mm` | `1.3 / 3.4 mm`（`hold`） | `12.7 mm` / `12.4 mm` | `0.0 N` | `16/16` |
| MuJoCo 纯视觉 RHANet（`κ = 0.50 1/m`） | `1.81 / 5.72 mm` | `5.12 / 11.95 mm` | `18.5 mm` | `0.0 N` | ✅ |
| MuJoCo 纯视觉 RHANet（`κ = 1.00 1/m`） | `2.47 / 8.87 mm` | `5.24 / 11.81 mm` | `20.5 mm` | `0.0 N` | ✅ |
| MuJoCo 纯视觉 RHANet（`κ = 0.50`，`+40 mm` 偏置） | `2.01 / 5.04 mm` | `5.98 / 12.22 mm` | `18.4 mm` | `0.0 N` | ✅ |
| MuJoCo 起步 / 制动 / 站立（`return_stand`） | `四足着地 100%` | `制动末速 0.008 m/s` | `3.7 mm`（站立）/ `11.7 mm`（回站） | `0.0 N` | ✅ |

> [!IMPORTANT]
> **独立部署模型与 MuJoCo 训练联动脚本的区别：**
> - 本仓库已内置可独立加载的 TorchScript 策略（`policy/b2_ar5_vf3/policy.pt`、`policy/b2_ar5_vf2/policy.pt`）和 `RHANet` 焊缝分割权重（`policy/vision/rhanet_dep_camcrack789_b2_stage1/best_ckpt.pth`），推理不依赖 Isaac Lab 或 RSL-RL。
> - `scripts/deploy_vf3_vision.sh`、`scripts/deploy_vf2_vision.sh`、`scripts/deploy_ve1_vision.sh` 等 MuJoCo 验证脚本会校核配套训练仓（`b2_z1_VD2`）中的 RSL-RL 检查点与 `b2_ar5_ve1.urdf`；可按需通过 `--checkpoint` 或环境变量 `VF3_VISION_PYTHON` / `VF2_VISION_PYTHON` 指定路径。

> [!NOTE]
> - `policy/b2_ar5_vf3/config.yaml` 与 `policy/b2_ar5_vf2/config.yaml` 中的 19 维关节顺序严格对应 Isaac Lab PhysX 关节顺序（`FL/FR/RL/RR_hip`、`joint1`、`FL/FR/RL/RR_thigh`、`joint2`、`FL/FR/RL/RR_calf`、`joint3..7`），其中 `joint3`、`joint5` 通过 `action_scale = 0.0` 锁定。
> - 进行 B2 + AR5 实机部署前，请先逐项落实 [VF2 / VF3 实机部署工程注意事项](docs/VF3_REAL_DEPLOYMENT_PRECAUTIONS_20261201.md)（局部切向防抖、`t_x ≥ 0` 起步夹角门控、相机外参与枪杆重力下垂复核及上电前检查清单）。

> [!CAUTION]
> **免责声明：使用者确认使用本代码产生的所有风险及后果均由使用者自行承担，作者不承担任何直接或间接责任。进行任何实机上电或运动测试前，必须先做好机械承托、急停准备与现场安全防护。**

## 准备

连同第三方子模块一起拉取仓库：

```bash
git clone --recursive https://github.com/yu-dondon-z/rl_sar_b2_ar5.git
cd rl_sar_b2_ar5
```

如需更新已有仓库：

```bash
git pull
git submodule update --init --recursive --recommend-shallow --progress
```

## 依赖

### 1. C++ / 实机编译依赖

```bash
# Ubuntu 20.04 / 22.04
sudo apt update
sudo apt install -y cmake g++ build-essential libyaml-cpp-dev libeigen3-dev \
  libboost-all-dev libspdlog-dev libfmt-dev libtbb-dev liblcm-dev
```

### 2. Python 视觉仿真与板载部署依赖

建议使用 Python `3.8–3.12`（Conda 或 `venv`），先安装匹配本机架构与 CUDA 版本的 PyTorch，再安装其余依赖：

```bash
# 核心视觉与控制依赖（同步记录于 deployment/vd2_real/requirements.txt）
pip install "numpy>=1.24,<2" "opencv-python>=4.8,<4.11" "Pillow>=9,<11" "PyYAML>=6,<7" scipy pytest

# MuJoCo 纯视觉闭环仿真依赖
pip install mujoco

# B2 PC4 板载 RealSense D435i 相机依赖
pip install "pyrealsense2>=2.54,<3"
```

### 3. 可选 ROS / ROS2 依赖（仅使用 Gazebo / ROS 节点时需要）

```bash
# ROS1 Noetic (Ubuntu 20.04)
sudo apt install ros-noetic-teleop-twist-keyboard ros-noetic-controller-interface \
  ros-noetic-gazebo-ros-control ros-noetic-joint-state-controller \
  ros-noetic-effort-controllers ros-noetic-joint-trajectory-controller \
  ros-noetic-joy ros-noetic-ros-control ros-noetic-ros-controllers ros-noetic-controller-manager

# ROS2 Foxy (Ubuntu 20.04) / Humble (Ubuntu 22.04)
sudo apt install ros-$ROS_DISTRO-teleop-twist-keyboard ros-$ROS_DISTRO-ros2-control \
  ros-$ROS_DISTRO-ros2-controllers ros-$ROS_DISTRO-control-toolbox \
  ros-$ROS_DISTRO-robot-state-publisher ros-$ROS_DISTRO-joint-state-publisher-gui \
  ros-$ROS_DISTRO-gazebo-ros2-control ros-$ROS_DISTRO-gazebo-ros-pkgs ros-$ROS_DISTRO-xacro
```

## 编译

### C++ `rl_sar` 框架编译（`build.sh`）

```bash
./build.sh        # 编译全部 ROS 功能包
./build.sh -m     # 仅使用 CMake 编译（实机部署，产物位于 cmake_build/bin）
./build.sh -mj    # 使用 CMake 编译并启用 MuJoCo 仿真支持
./build.sh -c     # 清理全部编译产物与软链接
./build.sh -h     # 查看完整编译选项说明
```

### B2 PC4 板载原生 I/O 库编译（`deployment/vd22_real` / `deployment/vd2_real`）

编译 `libvd2_io.so`、`b2_readback`、`z1_jog` 并自动执行离线 CTest（不连接真机或相机）：

```bash
# 在打包后的 VD22 板载目录或 deployment/vd2_real/ 目录下执行
bash build_board.sh
```

## 运行

### 仿真

#### 1. MuJoCo 纯视觉闭环仿真（`B2 + AR5` / `B2 + Z1`）

所有纯视觉脚本均在 MuJoCo 中渲染 640×480 前置 RGB 与后置对齐 RGB-D，经 `RHANet` 焊缝分割、编码器 FK 焊枪自遮挡排除及足端/IMU 运动补偿生成控制量，不向感知或策略输入任何世界坐标真值。

```bash
# VF3（推荐：B2 + AR5 腿 66->12 / 臂 74->7 解耦 P+I 闭环）
bash scripts/deploy_vf3_vision.sh

# VF3 全流程状态机（趴姿 -> 起立 -> 展臂 -> 后视对准 -> 跟踪 -> 制动 -> 收臂 -> 趴下）
bash scripts/deploy_vf3_vision.sh --lifecycle

# VF3 手动键盘交互全流程（终端按键：0 起立、1 展臂并对准、2 启动跟踪、9 停止收臂趴下）
bash scripts/deploy_vf3_vision.sh --manual

# VF3 无界面定时测试（例如 30 秒、曲率 1.0 1/m、注入 +40 mm 未建模横向枪尖偏置）
bash scripts/deploy_vf3_vision.sh --headless --no-vision-window --duration 30 --curvature 1.0 --eval-bias-y-m 0.04

# VF2（B2 + AR5 单网络 74->19 P+I 闭环）
bash scripts/deploy_vf2_vision.sh --lifecycle

# VE1（B2 + AR5 73->19 开环对照版本）
bash scripts/deploy_ve1_vision.sh

# VD22（B2 + Z1 70->18 双相机视觉行走仿真）
bash scripts/deploy_vd22_vision.sh
```

`deploy_vf3_vision.sh` / `deploy_vf2_vision.sh` 常用参数：
- `--checkpoint <路径>`：指定 RSL-RL 检查点文件
- `--speed <浮点>`：前进目标速度，范围 `(0, 0.4]` m/s（默认 `0.20`）
- `--curvature <浮点>`：仿真黑胶带道路最大曲率，范围 `[0.0, 1.0]` 1/m（默认 `0.50`）
- `--working-clearance-m <浮点>`：目标离地净空高度（默认 `0.025` m）
- `--eval-bias-y-m <浮点>`：仅评估用横向枪尖偏置（例如 `0.04`），用于验证 P+I 积分消除稳态误差能力
- `--vision-mode rhanet|classical`、`--vision-device cuda:0|cpu`
- `--headless`、`--no-vision-window`、`--duration <秒>`（`0` 表示持续运行直到手动停止）

#### 2. C++ MuJoCo 与 Gazebo（`rl_sar` 原有入口）

```bash
# C++ MuJoCo 仿真
./cmake_build/bin/rl_sim_mujoco <ROBOT> <SCENE>

# Gazebo 仿真（ROS2）
source install/setup.bash
ros2 launch rl_sar gazebo.launch.py rname:=<ROBOT>
# 新开终端启动控制程序：
source install/setup.bash
ros2 run rl_sar rl_sim
```

#### 3. Docker

Docker 仿真与部署说明见 [docker/README.md](docker/README.md)：

```bash
xhost +local:docker
cd docker && docker compose up -d
docker compose exec rl_sar bash
```

### 使用手柄或键盘控制

#### 视觉全流程与实机按键（`VF3 / VF2 --manual` 及 `VD22 run_real.py`）

| 宇树遥控器（`VD22`） | 键盘按键 | 状态切换与动作说明 |
| --- | --- | --- |
| `A` | `0` | 从趴姿起立并站稳（`prone → pre_stand → standing_up → stand_settle → standing`） |
| `Y` | `1` | 机械臂展开至工作/等待位并等待后视对准（`arm_prepare → rear_work_align → ready`） |
| `R1 + Y` | `2` | 启动双相机闭环视觉行走跟踪（`tracking`） |
| `X` | `9` | 制动减速并停止（`braking → return_stand`；在 `--manual` 或 `--sdk-arm-cycle` 中继续收臂趴下） |
| `B` | `9`（静止后） | 静止后收臂并趴下（`VD22` 实机模式） |
| `L1 + X` | — | 原生底层急停阻尼（可能失去支撑力，需做好现场保护） |
| — | 3 秒内连按两次 `P` / `Ctrl+C` | 做好机械承托保护后释放控制进入 PASSIVE 并退出 |

<details>
<summary>标准 <code>rl_sar</code> 运动控制手柄 / 键盘映射（点击展开）</summary>

| 手柄 | 键盘 | 功能说明 |
| --- | --- | --- |
| `A` | `Num0` | 插值站立至 `default_dof_pos` |
| `B` | `Num9` | 插值返回初始姿态 |
| `RB + DPadUp` | `Num1` | 启动基础运动 RL 策略 |
| `LY / LX / RX` | `W/S`、`A/D`、`Q/E` | 前后、左右、偏航速度指令 |
| 松开摇杆 | `Space` | 速度指令清零 |
| `LB + X` | `P` | 电机 Passive 阻尼模式 |
| `RB + Y` | `R` | 重置 Gazebo 仿真环境 |

</details>

### 真实机器人

<details>
<summary>Unitree B2 + 珞石 ROKAE AR5 — VF3 / VF2 74→19 P+I 闭环（点击展开）</summary>

#### 1. 策略接口契约（`policy/b2_ar5_vf3/config.yaml`）

- **控制频率**：`50 Hz`（`dt = 0.005 s`，`decimation = 4`），共 `19` 自由度（`12` 腿 + `7` 臂；`joint3`、`joint5` 锁定 `action_scale = 0.0`，其余活动关节 `action_scale = 0.25`）。
- **74 维观测排列顺序**：
  1. `velocity_commands`（3 维）：`[vx, 0, wz]`
  2. `ee_line_error`（8 维，位于由机载 IMU `gravity_b` 去倾斜得到的水平系 `H` 中）：
     - `5.0 * e_perp_h_clamped`（3 维）：严格正交于局部焊缝的横向点到直线误差（限幅 `±0.15 m`）与解耦竖直误差（限幅 `±0.25 m`）
     - `t_xy_h`（2 维）：局部观测焊缝的前向单位切向量（`t_x ≥ 0`）
     - `10.0 * I_t`（3 维）：带遗忘因子的有界积分 `I_t = clip(0.98 * I_{t-1} + dt * e_perp_h_clamped, -0.08, +0.08)`
  3. `base_ang_vel * 0.2`（3 维）
  4. `projected_gravity`（3 维）
  5. `joint_pos_rel`（19 维，`q - default_dof_pos`）
  6. `joint_vel_rel * 0.05`（19 维）
  7. `last_action`（19 维）
- **VF3 双分支解耦结构**：腿部 MLP 仅接收 `66` 维观测（严格剔除 `ee_line_error[3:11]`，零泄漏），输出 `12` 维腿动作；机械臂 MLP 接收完整 `74` 维观测，输出 `7` 维臂动作。

#### 2. 独立 TorchScript 加载示例

```python
import torch

policy = torch.jit.load("policy/b2_ar5_vf3/policy.pt", map_location="cpu").eval()
obs = torch.zeros(1, 74, dtype=torch.float32)
with torch.inference_mode():
    action19 = policy(obs)  # 输出形状: (1, 19)
```

#### 3. 实机上电前必查项

上机前必须逐项核对 [VF2 / VF3 实机部署工程注意事项](docs/VF3_REAL_DEPLOYMENT_PRECAUTIONS_20261201.md) 中的 6 项清单：
1. 复核后置 D435i 外参与 1.1 m 焊枪重力下垂（静态工作位横向及高度误差均 `≤ 5 mm`）。
2. 检查叠加图 `latest_dual_overlay.png` 中绿色枪体排除轮廓是否紧贴真实焊枪，且 `|t_enc - t_img| ≤ 40 ms`。
3. 校核 IMU `gravity_b` 模长在 `[0.98, 1.02]` 且水平倾角零偏 `< 0.5°`。
4. 切入 `tracking` 前确保车身与焊缝夹角 `< 45°`（`t_x > 0.707`）。
5. 确认直道切向角 `atan2(t_y, t_x)` 波动 `< ±3°`，且无视觉支持等待时 `freeze_integral = True`。
6. 实机首跑将 `working_clearance_m` 设为 `0.035–0.045 m` 安全余量，并先验证按 `9` 停止与收臂链路。

</details>

<details>
<summary>Unitree B2 + Unitree Z1 — VD22 B2 PC4 板载视觉行走部署（点击展开）</summary>

#### 1. 硬件连接拓扑（`deployment/vd22_real/b2_pc4.json`）

- **板载主机**：`unitree-b2-pc4`（`192.168.123.164`）
- **B2 DDS 与内置前相机**：网卡 `eth0`
- **后置相机**：Intel RealSense D435i 直连 PC4 本地 USB（USB 2.x 自动切换 `640×480@15fps`，USB 3.x 使用 `30fps`）
- **Z1 机械臂**：连接 PC4 本机 `z1_ctrl` SDK 服务（`127.0.0.1:8071` / 本地 `8072`）

#### 2. B2 PC4 板载分步联调命令

```bash
# 第 1 步：编译板载原生 C++ 库并运行离线 CTest（不连接真机）
bash build_board.sh

# 第 2 步：离线自检（校验打包清单、策略、双视觉留存图、状态机与原生命令映射）
python3 run_real.py --check
python3 board.py offline

# 第 3 步：静止影子模式（需独立承托机械臂，不发送运动指令）
python3 board.py shadow --help

# 第 4 步：独立准备模式（仅验证 0 起立 / 1 抬高送枪保持 / 9 停止，不启动视觉行走）
python3 run_real.py --run --prepare-only --interface eth0 \
  --supported-passive --level-ground-confirmed --display

# 第 5 步：完整视觉行走模式（半增益 LOWCMD 单段展开 + 双相机视觉行走）
python3 run_real.py --run --sdk-prepare --sdk-arm-cycle --reference-unfold \
  --interface eth0 --supported-passive
```

> [!CAUTION]
> 初始 `PASSIVE` 握手（`--supported-passive`）以及退出释放（双按 `P` 或 `Ctrl+C`）前，必须确保机械臂和工具具有可靠的外部机械承托。详细边界条件与日志格式见 [deployment/vd22_real/README.md](deployment/vd22_real/README.md)。

</details>

<details>
<summary>其他继承自 <code>rl_sar</code> 的实机（Go2 / Go2W / G1 / A1 / Lite3 / D1）（点击展开）</summary>

使用 `./build.sh -m` 编译后可直接运行：

```bash
./cmake_build/bin/rl_real_go2 <网卡名> [wheel]
./cmake_build/bin/rl_real_g1 <网卡名>
./cmake_build/bin/rl_real_a1
./cmake_build/bin/rl_real_lite3
./cmake_build/bin/rl_real_d1 <本地IP> <机器人IP>
```

</details>

### 离线验证与回归测试

```bash
# B2 + AR5 VF2 / VF3 水平系 H 观测器、TorchScript 与 MuJoCo 回归测试
pytest tests/test_vf2_mujoco_vision.py tests/test_ve1_mujoco_vision.py

# B2 + Z1 VD22 状态机、视觉几何、时效门控与原生指令映射测试
pytest tests/test_vd22_*.py
```

## 目录结构与策略配置

```yaml
# B2 + AR5 导出策略与配置文件
policy/b2_ar5_vf3/config.yaml              # 19 DOF 关节顺序、74 维 P+I 接口契约与 TCP 外参
policy/b2_ar5_vf3/policy.pt                # 主推荐 VF3 TrackStop v2 TorchScript（74 -> 19）
policy/b2_ar5_vf3/policy_track_4250.pt     # 备选 VF3 Track 4250 轮 TorchScript
policy/b2_ar5_vf3/profile.json             # 实测评估指标与 SHA-256 校验值
policy/b2_ar5_vf2/config.yaml              # VF2 单网络 74 -> 19 接口配置
policy/b2_ar5_vf2/policy.pt                # VF2 Stage 3 TorchScript（model_5000）
policy/b2_ar5_vf2/policy_stage4_rear_fov.pt# VF2 Stage 4 后视抗遮挡 TorchScript（model_2500）
policy/vision/rhanet_dep_camcrack789_b2_stage1/best_ckpt.pth  # RHANet 焊缝分割权重

# MuJoCo 纯视觉闭环仿真与全流程脚本
scripts/deploy_vf3_vision.sh               # VF3 一键启动脚本
scripts/deploy_vf2_vision.sh               # VF2 一键启动脚本
scripts/deploy_vf2_vision.py               # VF2 / VF3 纯视觉闭环主程序
scripts/vf2_mujoco_contract.py             # 水平系 H 观测器、VF3 双分支网络与 TorchScript 导出
scripts/ve1_lifecycle.py                   # 全流程状态机（趴姿 <-> 视觉跟踪 <-> 趴姿）
scripts/ve1_gun_mask.py                    # 7 轴编码器正运动学焊枪自遮挡掩码
scripts/deploy_vd22_vision.sh              # VD22（B2 + Z1）MuJoCo 双相机仿真入口

# B2 PC4 板载实机部署包
deployment/vd22_real/                      # VD22 实机运行入口、打包脚本、在线双视觉与状态机
deployment/vd2_real/                       # 共用原生 C++ 通信库（unitree_sdk2 + Z1 SDK）与相机封装

# C++ rl_sar 主框架与机器人模型描述
src/rl_sar/                                # C++ 状态机、libtorch/ONNX 推理、仿真与实机节点
src/rl_sar_zoo/b2_z1_no_gun_description/   # B2 + Z1 URDF/MJCF 模型与 ROS 配置
```

## 文档索引

- [VF2 / VF3 点到直线闭环实机部署工程注意事项与检查清单](docs/VF3_REAL_DEPLOYMENT_PRECAUTIONS_20261201.md)
- [VD22 B2 PC4 板载部署与安全边界说明](deployment/vd22_real/README.md)
- [VD2 板载编译、相机预览与外参标定说明](deployment/vd2_real/README_板载编译与运行.md)
- [工作区文档总索引](docs/README.md)
- [脚本索引](scripts/README.md) · [测试索引](tests/README.md)

## 引用

如果您使用了本仓库或上游 `rl_sar` 框架代码，请引用以下文献：

```bibtex
@software{fan-ziqi2024rl_sar,
  author = {fan-ziqi},
  title = {rl_sar: Simulation Verification and Physical Deployment of Robot Reinforcement Learning Algorithm.},
  url = {https://github.com/fan-ziqi/rl_sar},
  year = {2024}
}
```

## 致谢

本项目基于 [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar) 开发，并使用了以下开源代码库的部分组件：

- [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar)
- [unitreerobotics/unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2/tree/2.0.0)
- [unitreerobotics/unitree_legged_sdk](https://github.com/unitreerobotics/unitree_legged_sdk/tree/v3.2)
- [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
- [DeepRoboticsLab/Lite3_MotionSDK](https://github.com/DeepRoboticsLab/Lite3_MotionSDK)
- [AgibotTech/agibot_D1_Edu-Ultra](https://github.com/AgibotTech/agibot_D1_Edu-Ultra)
