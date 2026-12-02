# VD22 独立准备模式交付

日期：2026-11-22。软件和板载离线验证完成；本轮没有启动控制器、相机采集或实机运动。

## 两处修正

- `VD22_TIMING_TAKEOVER_20261122.md` 第2节明确为11/21历史测量，链接11/22已通过六轴范围检查的当前起点。
- 相机退出时清空 `vision_message`，诊断原因保留 `camera process exited`，不再归因为最后一帧过期；新增回归测试。

## 独立准备模式

`run_real.py --run --prepare-only` 复用历史起立与关节插值，只允许0起立、1抬高送枪、9停止保持。到位状态是 `staging_hold`，不是视觉ready。2禁用，不加载actor、不执行视觉伺服、不初始化足端里程计、不要求足压换算；原始足压仍按原样记录于反馈副本。完整跟踪模式的依赖保留。

场地必须平坦，地面位于基座原点下方，枪的运动范围没有凸起障碍。按实测重力构建穿过基座原点的水平面，要求整杆在其上方至少3cm、模型机身净空至少5mm。此平面是显式场地假设下的保守上界，不是实测地面。未建模打印件仍需现场核查。不自动下降到工作面，不收臂或趴下。

初始SDK握手可能进入PASSIVE，臂和枪仍须有独立承托；不要求整机吊装。9/Ctrl+C是软件停止保持，不保证断电、断链或进程崩溃后承重。释放保持需在held/stopped状态、负载已承托时连续两次大写P确认。

## 验证证据

- PC4独立目录 `/home/unitree/vd22_prepare_runtime_20261122`：编译及4项C++测试通过。
- `run_real.py --check`：27项Python回归全部通过、无跳过；23个actor黄金样本最大目标误差 `2.384185791015625e-7 rad`；双视觉fixture通过。这些均为离线，不是实机运动验证。
- 本地日志：`outputs/vd22_prepare_board_check_20261122.log`。
- 离线几何回放：`outputs/vd22_prepare_only_review_20261122/geometry.json`，582个参考样本、11.64s。最小基座原点水平面净空0.170547m、最小机身模型净空下界0.027262m。
- 回放组合了不同时间留存的臂与腿起点，使用理想参考跟随，并非同步实测轨迹；以上数值不能当作真实离地或动态安全验收。
- 包：`outputs/vd22_prepare_runtime_20261122.tar.gz`。
- SHA256：`b11de51af19b0cdf6e82c33d25613b173629f749dca53df4be4703f861372254`，板载一致。旧包未覆盖。
- 板载现有NumPy/SciPy版本警告仍存在，本轮未修改环境，离线检查通过。

## 现场下一步

只有上述场地与初始承托条件满足后，在B2 PC4前台终端运行：

```bash
cd /home/unitree/vd22_prepare_runtime_20261122
/usr/bin/python3 run_real.py --run --prepare-only --interface eth0 \
  --supported-passive --level-ground-confirmed --display
```

先按0观察站稳，再按1观察抬高送枪与保持，按9验证停止。保存 `live_*` 日志及现场反馈后再决定工作位下降和视觉闭环；当前不放行自动行走。
