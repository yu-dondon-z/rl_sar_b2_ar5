# VD16：Play 与双视觉 MuJoCo 仿真

2026-11-17。当前训练末次保存为 **model_6599.pt**，已做好独立 Isaac Lab Play、MuJoCo 真值诊断和 RHANet 双视觉仿真入口。**动作回放完成 30 秒，重复迈腿和枪轴偏差改善；抬脚偏低、冲击未全面改善，连续双视觉仍未通过。** 不替换旧默认 actor，不发布实机。

## 直接观看

Isaac Lab Play（训练教师命令，不含图像识别，默认一个 30 秒回合）：

```bash
cd /home/dong/b2_z1_VD2
bash scripts/play_vd16.sh --viewer --real-time
```

MuJoCo 双视觉仿真（前 RGB／后 RGB-D → RHANet → VD16）：

```bash
cd /home/dong/rl_sar_b2_z1
bash scripts/deploy_vd16_vision.sh
```

第二条默认打开 MuJoCo 和前后视识别两个窗口，**不设时间上限**，关闭 MuJoCo 窗口或 Ctrl+C 退出；视觉失效或物理保护仍能终止。当前实跑在约 9 秒发生工作点跳变而停止，不能把这个入口当成已经稳定运行的部署。没有黑色幕布几何，独立观看模型为渐变天空／250 m 远裁剪；机器人相机保持原标定和 6 m 裁剪、不渲染天空。入口使用已有 `crack_vision` 环境，不要改用缺少 MuJoCo 的 Isaac Python。

可选 `--duration 秒数` 定时取样；`--headless` 只关 MuJoCo 窗口，`--no-vision-window` 只关识别窗口，其余参数可用 `--help` 查看。速度、曲率等没有在 shell 中写死。

只看无视觉动作诊断：

```bash
cd /home/dong/rl_sar_b2_z1
bash scripts/play_vd16_mujoco_truth.sh --viewer
```

第三条使用真值命令，不能冒称视觉部署。所有新入口默认固定 6599，不自动选最新目录、管线测试模型或回退旧 actor；旧 VD14／VD15 入口保留。

## 模型与训练身份

```text
/home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd16_load_balance_amp/2026-11-17_09-11-39_vd16_load_balance_resume/model_6599.pt
SHA256: 7e0c04937f15fa582b9c3e42d97e0b578fafb2955bd384d94feafa6d96b4060d
```

原正式目录 `2026-11-16_23-32-08_vd16_load_balance_long_20261116` 完整保存到 3600；本次恢复后追加 3000 轮，最后保存 6599。**这不是原计划完整 10000 轮，也不据轮数或一次播放宣称收敛。** 两个正式 run 的归档 Python 源码与本轮修改前源码一致。本轮没有改奖励、PPO／AMP、驱动、速度限制、模型安装、相机标定或进行学习。

两端先校验真实 VD16 实验身份、保存的 balance／gait／posture／mount／geometry profile、实际奖励函数／权重／脚顺序、完整地面课程和驱动设置；不能给旧策略复制 metadata 冒充 VD16。actor 仍为 70 → 18，输出关节位置动作，`q_ref = q_default + 0.25 a`，不是 actor 直接输出关节力矩。沿用 1.1 m／2.93 kg 枪管、夹持到尖 0.75 m、法兰上方 0.10 m、0.95 m 工作距离的物理模型。

## 实跑结果

| 样本 | 结果 | 整枪—机器人保守净隙下界最小值 |
| --- | --- | --- |
| Isaac 单环境名义重置，seed 42，真实渲染／视频 | 30 秒，仅原生 time_out，无其他终止 | 33.20 mm |
| Isaac 四环境 mixed 重置，seed 42，无渲染 | 四环境均完成 30 秒，仅 time_out | 31.65 mm |
| MuJoCo 直线真值命令 | 30 秒，无保护／自动重置 | 33.10 mm |
| RHANet 双视觉，默认曲率 0.05，首次样本 | 8.04 秒，近端可见支持超界被误报为方向错误 | 33.02 mm |
| RHANet 双视觉，曲率 0，修正前对照 | 8.06 秒，同类后视支持超界停止 | 33.02 mm |
| RHANet 双视觉，支持不足分类修正后，默认曲率 0.05 | 9.12 秒，工作点跳变保护停止，未完成 30 秒 | 33.02 mm |

保守净隙针对 URDF 简化的整枪—机器人排除，排除父体 link06，不包括枪—地面，不能当作真实网格接触／穿透深度。这些有限样本也不是长期鲁棒性或实机验收。

## 与 VD15 既有日志比较

复用 VD15 最终 7999 的原始 200 Hz 日志，没有重跑旧基线。四脚按左前／右前／左后／右后排列。摆动峰值已扣除 32 mm 足半径；启动 2 秒后按实际速度命令门控识别同侧重复，未规定固定四脚顺序。

| 指标 | Isaac VD15 → VD16 | MuJoCo 真值 VD15 → VD16 |
| --- | --- | --- |
| 同脚重复事件／有效摆动 | 19／145 → 5／150 | 16／133 → 0／153 |
| 摆动峰值足底净空中位数，mm | 23.3／26.1／20.7／26.4 → 17.9／19.5／17.6／26.6 | 31.4／30.1／19.1／39.6 → 20.9／18.4／22.6／32.4 |
| 落脚 50 ms 向上力峰值 P95，N | 340／280／325／357 → 340／311／334／229 | 221／262／309／296 → 278／263／338／208 |
| 实际枪尖三轴 >3 Hz RMS，mm | 1.625 → 1.425 | 1.539 → 1.144 |
| 枪轴对命令的三维误差中位数，度 | 11.74 → 5.05 | 14.87 → 2.85 |
| 管体质心任务相对横向误差中位数，mm | 97.2 → 18.6 | 116.8 → 17.5 |
| 基座绝对 roll 中位数，度 | 1.57 → 0.61 | 1.44 → 0.33 |

重复迈腿和枪轴误差明显改善，但不能因此认定拖地／砸地解决。MuJoCo 左前、右前、左后约 95%／95%／87% 的摆动峰值仍低于 25 mm 目标；右后冲击改善，其他脚没有全面改善。MuJoCo 四脚摆动起落点水平位移中位数约 130／133／127／134 mm；这是脚在世界系中起落点的位移，不冒充机体行进步长。

3～29 秒内，实际有效飞行阶段的左右前腿基座平均高度差：Isaac 约 -0.5 → +5.5 mm，MuJoCo +5.5 → +4.7 mm；左右后腿约 +5.1 → -3.0 mm、-7.1 → -2.4 mm。**高度差未完全消除，Isaac 前腿这一项还变大**，不能只报告重复事件减少。

管体质心在机身系的实际绝对侧偏中位数，Isaac 约 209 → 166 mm、MuJoCo 157 → 148 mm，并没有变成居中零侧偏；新增训练目标约束的是相对焊缝任务的多余偏差，不强迫弯道负载始终在机身中线。这里只计算均匀枪管自身的质心，不是整机质心。负载侧偏与步态耦合仍不能凭这些样本认定为唯一根因。

高频口径沿用三阶 3 Hz Butterworth 双向高通、去 2 秒启动及两端各 1 秒；世界 Y 不总等于局部左右。MuJoCo 原生接触力按 `force[1:]` 对齐 `state[:-1]`。落脚为原 30 N／20 ms 重置／50 ms 事件协议，不与摆动计数混用。两仿真路径／初始朝向不同，只在各自引擎内比较。左右阶段高度使用真实飞行证据，缺测不能填零。

## 双视觉尚未通过的具体原因与本轮修正

首次默认曲线在 8.04 秒停止。保留图像中的后视裂缝段在拍摄时尚有支持，传感器拍摄→控制补偿后，其近端沿可见切线离机身约 **1.20287 m**，超过原 **1.20 m** 边界，所需近场外推也超过原 **0.25 m**。旧错误文字“方向不在机身后方”混淆了方向错误和支持不足。

本轮仅把这种超界及原 25 cm 近场缺口，分类为已有 `RearTargetSupportShortfall`：不生成新目标、不延长外推、不刷新旧帧，只允许已有 sensor-local 控制器零行走等待、按传感器运动传输最后接受的命令；有效且连续的支持恢复后继续。旧 VD12／VD13 仍停止。5 cm 远端外推、25 cm 近场外推、图像来源／时效、工作点连续性和全部物理保护保持不变。

修正后的默认双视觉样本出现 3 次等待、2 次恢复；第 3 次等待后重新计算的工作点跳变 **34.3 mm**，超过原 **29.0 mm** 连续性限值，9.12 秒停止。没有放宽这个限值，没有用滤波或真值隐藏跳变。456 次 actor 调用中，18 次等待不是有效视觉测量；其余 438 次跟踪中 223 次直接观测工作点、215 次估计，另外单独记录 56 次历史路径使用。最大接受帧龄 host 0.306 s／仿真 0.220 s，最大目标来源年龄 host 0.593 s／仿真 0.440 s；仿真 9.12 秒耗时约 12.26 秒，不宣称实时 50 Hz 图像推理。

结论是：**可以观看 VD16 候选，但不能宣称连续双视觉部署已成功。** 下一步若继续改部署，应定位等待前后所选裂缝段、局部切线与工作点重建的跳变，不凭这次视觉失败直接改训练奖励或追加短训。

## 证据与回归

- [Isaac 视频](/home/dong/b2_z1_VD2/outputs/vd16_final_review_20261117/isaac_6599/play_20261117_103234_lmsu7kvj/play.mp4)、[summary](/home/dong/b2_z1_VD2/outputs/vd16_final_review_20261117/isaac_6599/play_20261117_103234_lmsu7kvj/summary.json)、[mixed 四环境 summary](/home/dong/b2_z1_VD2/outputs/vd16_final_review_20261117/isaac_mixed_6599/play_20261117_105136_vmp7_uow/summary.json)。
- [MuJoCo 真值 summary](/home/dong/rl_sar_b2_z1/outputs/vd16_final_review_20261117/mujoco_truth_6599/play_20261117_103237_y_n1v081/summary.json)。
- [双视觉首次失败](/home/dong/rl_sar_b2_z1/outputs/vd16_final_review_20261117/mujoco_vision_6599/vision_20261117_105137_6wxek4t_/summary.json)、[直线对照](/home/dong/rl_sar_b2_z1/outputs/vd16_final_review_20261117/mujoco_vision_straight_6599/vision_20261117_105720_ek93r_dp/summary.json)、[分类修正后的结果](/home/dong/rl_sar_b2_z1/outputs/vd16_final_review_20261117/mujoco_vision_support_wait_6599/vision_20261117_110726__1w3z16a/summary.json)、[识别叠加](/home/dong/rl_sar_b2_z1/outputs/vd16_final_review_20261117/mujoco_vision_support_wait_6599/vision_20261117_110726__1w3z16a/latest_dual_overlay.png)。
- [步态／落脚／枪尖对照与训练快照](/home/dong/b2_z1_VD2/outputs/vd16_final_review_20261117/final_vs_vd15.json)、[管体质心／左右阶段高度对照](/home/dong/b2_z1_VD2/outputs/vd16_final_review_20261117/balance_vs_vd15.json)。复算脚本为训练仓库 `scripts/diagnostics/review_vd15_stage.py`、`review_vd16_balance.py`，后者使用真实 18 轴 FK 并核对记录 TCP，不用命令姿态冒充实际杆姿。
- VD12～VD16 训练侧 CPU 回归 204 项，部署侧 167 项通过；后者包括 VD16 新增 9 项身份／默认入口检查和支持不足新增 2 项边界／等待恢复检查。额外 VD5 回归首次因未设视觉模块路径而导入失败，按测试 README 补原 `PYTHONPATH` 后 39 项全部通过，不是仿真策略错误。
- TensorBoard 最后 500 轮总回报均值约 212.59，episode time_out／base_contact／tool_support 指标约 82.78%／10.17%／6.00%；这是混合站立／移动环境的 episode 汇总，不是上述动作事件的比例，也没有据此宣称收敛。

代码、原日志、失败证据和全部检查点保留；没有训练、导出／替换默认 actor、GitHub 上传、板载同步或实机操作。磁盘仍只剩约 12 GB，未清理用户数据。
