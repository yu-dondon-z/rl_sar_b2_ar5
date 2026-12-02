# B2 lost=5 拒绝接管复核

## 结论

### 当前修改（已同步独立板载候选包，尚未运动验收）

后续状态更新：下文中的“尚未同步/下一步迁移”是早先记录。现已完成迁移，候选目录为 `/home/unitree/vd22_sdk_healthfix_20261123`，旧目录保留。C++/Python ABI须整包配套，不可单独混用旧动态库。

板端复核：`ctest --test-dir build --output-on-failure` 6/6通过；`/usr/bin/python3 run_real.py --check` 43/43通过，输出 `robot_io=false`、`hardware_qualified=false`。NumPy/SciPy兼容警告仍存在，但本次未造成检查失败，不为此修改现有环境。仅验证离线逻辑，没有证明实机稳定性。

同时修正了另一处前台状态机问题：JOINTCTRL确认后仍处于 `sdk_wait`，而历史 `stand` 事件只接受 `idle`；现在明确完成该交接再进入站立，避免已确认但不推进。离线验证不等于实机起立通过。

已实现 `native/motor_health.h` 并接入真实反馈回调/发包线程：3秒连续健康反馈建立lost向量基线，接管时冻结。lost稳定非零不再单独视为电机故障；冻结后任何变化、错误标志、模式/频率异常、源时序异常仍锁存拒绝。原始lost从不清零。

联合条件：12轴mode=10、reserve[0]=0、reserve[1]在实验范围400–800Hz、bit_flag无组件故障且不充电；反馈连续且年龄不超过50ms。接管前没有本程序命令流，允许bit_flag的命令超时位存在；接管后仅在最多0.5秒内刷新捕获趴姿参考，必须确认命令超时位消失和JOINTCTRL反馈正常后才允许SDK准备流程继续，否则拒绝。不是放宽实际运行中的命令超时保护。

同步扩充C++/Python状态ABI，记录mode/frequency/baseline/ready/latched。原生基线回归通过：稳定非零、增长变化锁存、恢复原值不能解锁、启动变化重计时、健康故障锁存、源过期。io.cpp语法编译及Python编译检查通过。尚未完成新整包板端构建，不可混用旧动态库和新Python布局；没有替换板载程序或启动运动。

当前VD22将 `motor_lost!=0` 直接并入电机故障，过于粗糙。官方B2文档将lost定义为“电机丢包信息”，并另行定义reserve[0]为电机错误标志、reserve[1]为当前电机通信频率。不能把lost=5直接读成当前故障码5；文档也未明确其累计、锁存和复位规则，因此不宣称它必然只是历史计数。

## 已有采样，不再为此重复运动

板载 `/tmp/vd22_b2_lost_X7xxZ8/sample.csv` / `.json`：约4.98秒、488帧，只订阅rt/lowstate。

- DDS槽2是右前小腿FR_calf；lost始终5，无变化。
- 12轴reserve[0]全部0；reserve[1]均观察到534–538 Hz。
- 右前小腿mode=10，temperature=22；源年龄未超过100ms，无tick倒退。
- bit_flag=5：其中0x04为不充电，0x01为运控命令超时。采样时无本程序lowcmd写入，不能据此推断主动控制状态健康，也不能把这一位在控制期间屏蔽。
- DDS消息新鲜不等于逐电机测量时效已独立验证。

## 历史可复用方案

`patches/va15_motor_contract_v2_20261021/production/trial_motor_contract.hpp` 已包含每进程3秒启动窗口、当前故障/通信频率/mode/bit_flag检查、冻结lost基线，以及基线后任何变化锁存拒绝。其400–800Hz是当时的实验阈值，不是厂家认证值。历史文档记录该版本通过过静态试验，但不能直接代替当前带长枪验收。

下一步应迁移完整检查，而不是把any(lost)删掉：增加mode/frequency等原始遥测；区分未接管初始化与本程序写入后的反馈确认；保留实际故障、急停和超时；保留lost原值及变化记录。需特别处理获取底盘所有权期间的命令超时，不能因接管前bit_flag=5永久阻塞，也不能把接管后的超时默认为正常。

本轮未改变实际运动保护、未启动机器人、未更新板载运行包。不能依据这份报告直接重试起立。

## 官方依据

- https://doc-cdn.unitree.com/9/135/zh/9_135_zh （B2底层服务，当前电机状态字段及bit_flag）
- https://doc-cdn.unitree.com/9/139/zh/9_139_zh （B2故障信息）

本轮web工具检索异常，已直接通过HTTPS读取上述官方文档并核对内容。
