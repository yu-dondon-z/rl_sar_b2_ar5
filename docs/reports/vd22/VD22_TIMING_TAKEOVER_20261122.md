# VD22 实机部署前两项：时延门限与起点接管留证

日期：2026-11-22。范围：`deployment/vd22_real/` 运行仓。本文记录两项部署前准备工作的根因、已改代码和仍需现场验证的部分。不改变策略，不涉及 RL 训练。

## 1. 视觉帧年龄门限：0.25 s 与已有离线处理时延不匹配

### 根因

- 原 `run_real.py` 的 `visual_reference` 和 `live_control.py` 的 `tick` 各有一处 `0 <= now - capture_timestamp <= 0.25` 门限。实机的 `capture_timestamp` 是主机接收时间，不是硬件曝光时间。
- 而 `live_vision.py` 的 worker 在采集之后还要做：前后配对 → 编码器/IMU 对齐 → 前图解码 → `pipe.packet()`（前后推理 + 几何）。`CPU_REVIEW_20261121.md` 实测这一段前后处理 **0.35–0.43 s**（已是 channels_last 优化后、离线计算）。
- 如果现场处理耗时达到上述离线值，帧到达控制循环时会超过 0.25 s，`visual_reference` 返回 `None`，`LiveControl.tick` 在 tracking 态触发停止。已有回放说明门限存在明显冲突，但不能由少量离线耗时断言所有现场帧都必然超时。
- 这同时与 `MotionCompensatedVisualController` 自身配置矛盾：它的 `stale_timeout_s=1.0`，且 `SensorMotionHistory.relative()` 就是为把 capture 时刻的视觉点搬运到 control 时刻而设计的（容忍 1 s 内年龄）。0.25 s 门限把这个运动补偿直接架空了。
- 另外 worker 已经产出 `completed`（处理完成时刻），但 `run_real.py` 原先只读 `msg['packet']`，把 `completed` 丢弃，导致控制循环里没有任何时延测量可据。

### 已改（代码）

1. `live_control.py` 新增 `VISION_MAX_CAPTURE_AGE_S = 0.9`；`run_real.py` 导入该常量，两处 0.25 门限都改用 `VISION_MAX_CAPTURE_AGE_S`。
2. `visual_reference` 返回 `capture_age_s = now - min(captures)`。
3. `run_real.py` 主循环接收 `msg['completed']`，control.jsonl 每行新增 `vision_capture_age_s` 与 `vision_completed_age_s`。

### 0.9 的边界（务必读）

- 下界必须大于实测处理时延（0.35–0.43 s），否则仍会全拒。
- 暂定门限保留在控制器过期阈值 `stale_timeout_s=1.0` 以内；该阈值只是拒绝规则，不保证 1 秒内的运动补偿精度，仍需用实际运动验证。
- **0.9 是暂定值，不是验收值。** 上机后用 control.jsonl 里 `vision_capture_age_s` 的典型值 + 尾部延迟来定死；不要在看数据之前再往下调回 0.25。

### 仍需现场验证（对应 TODO 第 7 项）

- 采集 → 配对 → 排队 → 推理 → 几何 → 控制 的端到端帧年龄分布（现在能直接测）。
- 0.35–0.43 s 延迟下，capture→control 运动补偿的控制表现是否可接受。
- 200 Hz 反馈读取与 50 Hz 控制循环之间是否有间隙。

## 2. Z1 起点接管：第二轴 −0.0995 rad 低于模型下限 0

**本节是 11 月 21 日的历史测量，不再描述当前阻塞。11 月 22 日新起点第二轴为 +5.3184°（约 +0.0928 rad），六轴 checkAngle 均通过，jointProtect 修正量均为 0，见[当前起点记录](VD22_CURRENT_START_20261122.md)。模型范围冲突已对该采样姿态解除，实际连续接管仍需验证。**

### 根因

- 11/21 实测第二轴约 −0.09953 rad（−5.70°），但 URDF 界（`run_real.py` 的 `bounds()`）与厂家 `Z1Model` 36/37/38 的名义下限都是 0。
- Python 侧 `LiveControl.check_target` 直接拒绝（`target outside model limits; acquisition refused without clipping`）；native 侧 `checkAngle` 拒绝、`jointProtect` 把第二轴夹到 0（delta≈+0.0995 rad），其余轴不变。
- 后果：若夹到 0 再接管，第一次 LOWCMD 目标与实测起点不一致，产生目标跳变（ISSUES 报告已估算 TCP 差 41/74 mm）。

### 已改（代码）

1. `check_z1_model.cpp` 支持从 argv 传入 6 个实测角度（缺省回退到 11/21 记录值），输出格式不变，原有 MODEL_LIMIT_REVIEW 不受影响。
2. 新增 `takeover_evidence.py`：读 `read_supported_start.py` 的 summary.json，用**实测** q 跑 `check_z1_model`，合并输出一份"实测起点 + checkAngle + jointProtect 夹持量"证据，并直接标出哪个关节被夹、夹多少。全程只读、不发送 LOWCMD、不新开 Z1 客户端。

### 现场两步用法

```text
python3 read_supported_start.py --supported-passive-confirmed --bundle <bundle>
python3 takeover_evidence.py --summary <out>/summary.json --check-model ./check_z1_model
```

### 仍需现场验证（对应 TODO 第 2 项）

- 用**当前**六轴反馈（不用 11/21 数据）跑上面两步。
- 核对实物姿态、控制器模式、反馈角定义，以及厂家允许的收折姿态接管方式。
- 明确起点差异的处理依据（不靠夹 0、猜偏置、伪造编码器或绕过限位）。
- "接管后"的连续性看 `run_real.py` 的 control.jsonl（每拍 q/qd/command），对照 `takeover_evidence` 的"接管前"记录，确认启动无未经规划的目标跳变。

## 改动文件

- `deployment/vd22_real/live_control.py` —— 新增 `VISION_MAX_CAPTURE_AGE_S`，门限改用它。
- `deployment/vd22_real/run_real.py` —— 导入常量、门限改用、返回/记录 `capture_age_s`、接收 `completed` 并记录 `vision_completed_age_s`。
- `deployment/vd22_real/check_z1_model.cpp` —— 支持 argv 六轴输入。
- `deployment/vd22_real/takeover_evidence.py` —— 新增，合并 PASSIVE 起点与厂家模型检查。

以上均为软件/离线改动，未在实机运行；不构成任何实机动作验收。

## 3. 本轮补齐及板载检查

新版本：`vd22_timing_runtime_20261122`。包 SHA256：
`9a7f0835ea55ddac603b7f85e9b813e79c0fac5138b87c54ab98d1f907459fa2`。
本地与板载压缩包校验一致，板载安装位置 `/home/unitree/vd22_timing_runtime_20261122`，没有覆盖历史目录。

- `vision_timing.py` 统一 0.9 s 暂定门限，补齐原 `arm_preparation.py` 遗留的 0.25 s。
- 拒绝帧也记录年龄；worker 在几何/配对失败时携带原始接收时间和实际完成时间。没有新帧时间时保留空值，不沿用上次完成时间冒充当前帧。
- 原日志的 `vision_capture_age_s`、`vision_completed_age_s` 保留，增加两路分开年龄和 `vision_rejection_reason`。
- 打包采样脚本、留证工具、厂家模型源码及 `build_model_check.sh`。模型检查器单独链接已安装的厂家控制器库，全程不构造机器人 IO。
- 检查器拒绝错误数量、非数值和非有限角度；留证工具使用显式六轴实测参数，并记录输入文件和检查器哈希。

板载结果：C++ 4/4、Python 22/22、actor 黄金样本 23 个通过，最大目标误差 `2.384185791015625e-7 rad`。
22 项回归包含 0.5 秒帧跨对准与跟踪、拒绝帧年龄、未来时间和完成时间缺失处理。
日志：[板载编译与离线检查](../../../outputs/vd22_timing_board_check_20261122.log)。

另外，用板载保留的 **11 月 21 日** summary 跑留证工具，三个厂家模型均报告第二轴夹限约 +0.099529 rad；非法参数测试 3/3 通过。这只是工具回归，不是新采样或当前接管结果。
本轮未调用起点采样脚本、未启动 z1_ctrl、未打开电机通信或进行运动。

下一步从当前起点与足压核对开始；不重复板载安装检查。若现场负载承托条件已确认，再单独进行新的 PASSIVE 起点采样并输出留证结果。
