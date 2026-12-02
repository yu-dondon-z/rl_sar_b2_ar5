# B2+Z1 仿真与部署文档

2026-12-01：[VF2 / VF3 点到直线闭环实机部署工程注意事项](VF3_REAL_DEPLOYMENT_PRECAUTIONS_20261201.md)：面向 B2 + ROKAE AR5（19 DOF，`74 → 19` 水平系 `H` P+I 闭环），梳理局部切向 `t_xy` 防抖、`t_x ≥ 0` 起步夹角与遮挡边界、无标记部署下 `e⊥ / I_t` 能力边界及上电前检查清单。

2026-11-24：[VD22训练到实机部署总览](reports/vd22/VD22_TRAIN_TO_REAL_HANDOFF_20261124.md)：训练／MuJoCo／板载目录、成熟V12参考程序、当前r4包及现场进度。两段展开已完成，按9回收第二轴故障待解决；以下旧版状态为历史记录。

2026-11-18 后续：[VD20机身／枪轴对齐修正](reports/vd20/VD20_ALIGNMENT_STATUS_20261118.md)已在训练仓实现并完成程序检查，正式长训未启动、没有发布新actor。旧VD14部署与VD19回放不改。本次无训练进程，VD19末次完整保存5000；下文“原训练继续”为4250轮时的历史快照。

2026-11-18：[VD19训练阶段检查](reports/vd19/VD19_STAGE_REVIEW_20261118.md)。固定4250轮CPU MuJoCo完成30秒，但前腿摆动失衡、重复步增多，暂不替换VD14或新增VD19双视觉部署；原训练继续，奖励未改。

**2026-11-17，VD16当前末次模型6599已接入独立Play与MuJoCo仿真**：两端动作完成30秒，重复迈腿和枪轴误差改善，但抬脚偏低、冲击未全面改善；双视觉修正支持不足分类后仍在9.12秒因工作点跳变停止，未验收。`bash scripts/deploy_vd16_vision.sh` 默认双窗口／不限时，仍可能触发保护。[结果与命令](reports/vd16/VD16_PLAY_MUJOCO_20261117.md)；[原训练／恢复说明](../../b2_z1_VD2/docs/VD16_LOAD_BALANCE_TRAINING_20261116.md)。旧入口及默认actor保留。

2026-11-16：新增 **VD15 最终7999 独立仿真候选**。Isaac名义、MuJoCo真值与RHANet双视觉各完成30秒；抬脚提高，但冲击及枪尖高频摆动未全面改善，尚未验收、不替换旧默认actor。直接观看双视觉：`bash scripts/deploy_vd15_vision.sh`（双窗口、不限时、原保护保留）。[结果与命令](reports/vd15/VD15_PLAY_MUJOCO_20261116.md)。

此前VD14最终5999（75cm夹持点／0.95m工作距离）及全部旧入口保留。VD14姿态和视觉接口修正记录仍见下表，不把它们当作VD15效果。

| 用途 | 入口 |
| --- | --- |
| VF2 / VF3（B2+AR5）点到直线闭环实机部署注意项与上电检查清单 | [实机部署工程注意事项](VF3_REAL_DEPLOYMENT_PRECAUTIONS_20261201.md) |
| VD16末次6599：Play、MuJoCo真值与双视觉，未验收 | [启动命令、实测改善与视觉失败](reports/vd16/VD16_PLAY_MUJOCO_20261117.md) |
| VD15最终7999：Play、MuJoCo真值与双视觉 | [启动命令与实际结果](reports/vd15/VD15_PLAY_MUJOCO_20261116.md) |
| VD15：新增抬脚／节奏目标、原训练与恢复 | [训练说明](../../b2_z1_VD2/docs/VD15_SWING_RHYTHM_TRAINING_20261116.md) |
| 当前VD14：Play、MuJoCo、双视觉命令与真实结果 | [VD14实跑记录](reports/vd14/VD14_PLAY_MUJOCO_20261116.md) |
| VD14：姿态奖励、训练与恢复 | [训练说明](../../b2_z1_VD2/docs/VD14_POSTURE_TRAINING_20261116.md) |
| 当前VD13：Play、MuJoCo启动与实际结果 | [Play／MuJoCo记录](reports/vd13/VD13_PLAY_MUJOCO_20261116.md)，明确区分动作回放和视觉闭环 |
| 当前VD13：模型验证、训练决定与证据 | [VD13候选报告](reports/vd13/VD13_MOUNT75_DECISION_20261115.md) |
| 当前VD13：训练、TensorBoard、中止恢复 | [训练说明](../../b2_z1_VD2/docs/VD13_MOUNT75_TRAINING_20261115.md) |
| 项目简要流程 | [项目方案](B2_Z1_PROJECT_PLAN_20261113.md) |
| VD12历史对照：最终模型Play | [Isaac与MuJoCo记录](reports/vd12/VD12_FINAL_PLAY_MUJOCO_20261114.md) |
| VD12历史对照：真实双相机闭环 | [视觉部署记录](reports/vd12/VD12_VISION_DEPLOYMENT_20261114.md)，后视支持不足停止，连续视觉未通过 |
| 历代效果／穿模／落脚／枪尖抖动证据 | [阶段评估](reports/README.md) |
| 旧版部署说明与历史交接 | [历史归档](archive/README.md) |
| 当前工具、共用模块与测试 | [脚本索引](../scripts/README.md)、[测试说明](../tests/README.md) |
| 板载包与旧补丁（保留，不在本次操作范围） | [板载说明](../deployment/vd2_real/README_板载编译与运行.md)、[补丁索引](../patches/README.md) |
| 两仓整理、备份与恢复 | [维护记录](maintenance/README.md) |

识别与转换已补像素证据、工作点连续性拒绝和有符号四元数传输，参考训练的转换而不接训练真值；目标仍会使用有界历史／估计。VD14后视支持不足零行走等待／恢复的60秒样本完成，不代表新VD16或实机验收。源码、依赖与旧模型清单见 [VD14 GitHub快照](VD14_GITHUB_SYNC_20261116.md)，本次VD16未上传。不追加短训，不替换默认actor或发布实机。旧版本条目保留作历史对照。

日常说明放在 `docs/`；阶段评估放在 `docs/reports/<版本>/`；历史方案放在 `docs/archive/<版本>/`。历史记录中的命令不视为当前推荐。
