# 四足蜘蛛机器人爬楼梯仿真

专用爬楼研究仓库：从 Feudal3D `train/hexapod-summit` 分支的台阶仿真代码抽出，集中做**四足蜘蛛机器人爬楼**的步态/形态搜索。结构 CAD 正本仍在 `feudal3d` 仓库 `examples/quadruped/quadruped.f3d.json`；本仓库的 `--real-quad` 模型是它的 MuJoCo 简化近似，不是实物验收模型。

> 当前结论先说清楚：仓库里已有训练种子和自动续训脚本，但**没有任何结果表明实物机器人已经能爬楼梯**。所有 `peak_climb_m`、训练分数、视频都是简化动力学仿真结果。

## 仓库内容

| 路径 | 内容 |
|---|---|
| `sim/train_stairs.py` | MuJoCo 楼梯环境、接触/力矩/姿态惩罚、地形步态 rollout、训练/评估/录像底层 |
| `sim/terrain_gait.py` | 分阶段地形步态控制器与逆运动学 |
| `sim/train_stair_morphology.py` | 步态 + 腿节/足端/配重等形态参数的 CEM 联合搜索 |
| `sim/autopilot_realquad.py` | **实物四足几何**续训接力：`--real-quad`，4 腿 × 3 舵机，110/220 mm 腿节，100 mm 级台阶工况 |
| `sim/autopilot_quad.py` | 理想化大四足对照实验：更长腿、质量缩放、配重，不代表实物 |
| `sim/quadruped_stairs.py` | 8 舵机矢状面四足筛选模型；腿没有偏航自由度，只用于粗略比较 |
| `sim/flat_walk.py` | 平地 creep 爬行步态参数搜索、评估和录像；奖励直行、支撑和抗偏航，显式惩罚跳跃/横漂 |
| `sim/quad_direct.py` + `sim/locomotion.py` + `sim/robot-quad.json` | 实物四足速度指令爬行控制器：三足支撑、逐腿摆动、IK、PD、速率/延迟/力矩约束；从 `feudal3d` 仿真桥复制过来作为平地基准 |
| `sim/test_stair_models.py` | 物理/运动学/控制器回归测试 |
| `seeds/` | 续训种子策略；不让大体积 `runs/` 进库 |
| `sim/results/250mm-open-180mm-policy-20261104.json` | 六足 250 mm 镂空台阶历史基线，主要供回归测试复现 |

## 当前种子状态（2026-12-01 整理）

| 种子 | 含义 | 记录指标 | 注意 |
|---|---|---:|---|
| `seeds/quadreal-r1445.json` | 实物几何接力最新点 | 训练内 best reach 0.386 m；独立评估成功率 0 | 用于延续 `quadreal` 搜索链，不代表最佳表现 |
| `seeds/quadreal-r1187.json` | 实物几何历史较高 reach | 训练内 peak climb 0.644 m | 不是完整爬楼成功；仍需复核是否与最新物理惩罚口径一致 |
| `seeds/quad4-r23.json` | 理想化四足对照 | 训练内 peak climb 0.789 m | 腿长/质量/配重偏离实物，不能外推 |
| `seeds/flat-creep-walk.json` | 平地 creep 步态冠军 | 8 s 前进 0.733 m，横漂 0.005 m，偏航 -0.001 rad，无腾空样本 | 只是确定性 MuJoCo 行走筛选；舵机零位、摩擦和连续扭矩未标定 |
| `seeds/spider-11step-eightleg-gap20-train-1801.json` | 旧八肢默认策略 | 历史对照 | 保留给 `train_stair_morphology.py` 默认参数和六足/八肢对照 |

`autopilot_realquad.py` 的目标工况：11 级镂空台阶、踏面 180 mm、缝 20 mm、每级高 100 mm、landing 600 mm；实物四足使用 4.4/8.3/8.3 N·m 执行器假设。`autopilot_quad.py` 是另一组理想化高腿长对照，不要混用结论。

## 安装

需要 Python 3.10+：

```powershell
cd E:\code\quadruped-stairs
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r sim\requirements.txt
```

本机开发时可临时复用 Feudal3D 已装好的环境：

```powershell
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe -m unittest discover -s sim -p test_stair_models.py -v
```

## 自验

```powershell
cd E:\code\quadruped-stairs
.\.venv\Scripts\python.exe -m unittest discover -s sim -p test_stair_models.py -v
```

当前 12 个回归测试覆盖：逆运动学、腿长/横向缩放、地形高度图、踏板缝隙、分阶段步态重置、接触落地判定、髋/臂形态参数和配重控制。

## 跑训练

### 平地 creep 行走

平地不要再走 `train_stairs.py --method sine`：那个开放正弦控制在零台阶目标下会学出“弹跳前进”。平地基准使用 `flat_walk.py` 的 creep/IK 控制器，逐腿摆动、尽量保持支撑，并把腾空、横漂和偏航放进惩罚。

```powershell
cd E:\code\quadruped-stairs
# 评估当前冠军
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe sim\flat_walk.py evaluate --policy seeds\flat-creep-walk.json --seconds 8
# 录固定机位视频
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe sim\flat_walk.py record --policy seeds\flat-creep-walk.json --output sim\runs\flat-creep-walk.mp4 --seconds 8 --camera fixed
# 继续搜索步态参数
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe sim\flat_walk.py train --seconds 8 --generations 5 --population 12 --workers 6 --seed 2028 --output sim\runs\flat-creep-new.json
```

当前冠军参数见 `seeds/flat-creep-walk.json`：周期 1.201 s、duty 0.742、抬脚 42.8 mm、指令速度 0.107 m/s、腿部 spread 0.914、身体高度 190 mm。8 秒仿真前进 0.733 m，实际平均速度约 0.092 m/s；这只是平地行走仿真，不证明实物能爬楼。

### 爬楼梯

实物四足几何接力续训（每轮 8 代 CEM，结果写 `sim/runs/quadreal-r*.json/mp4`）：

```powershell
cd E:\code\quadruped-stairs
.\.venv\Scripts\python.exe sim\autopilot_realquad.py
```

理想化四足对照接力：

```powershell
.\.venv\Scripts\python.exe sim\autopilot_quad.py
```

8 舵机矢状面筛选模型的小搜索（只用于快速试参数，不代表现在的 12 舵机蜘蛛腿）：

```powershell
.\.venv\Scripts\python.exe sim\quadruped_stairs.py --generations 1 --population 8 --seconds 20 --output sim\runs\quadruped-8servo-screen.json
```

`sim/runs/` 已 gitignore。训练视频和大量中间 JSON 不进仓库；需要长期保留的冠军策略复制到 `seeds/` 并在 README 更新含义。

## 外部参考拆解：`chenpeiting/spider`（2026-12-01）

参考仓库已下载到 `E:\别人的code\spider`（zip 快照，不是 git clone）。它是 Hiwonder SpiderPi 18 舵机六足的 CPG + RL 爬楼项目，**不能直接使用**，但有几项值得移植到本仓库：

- 控制结构：周期性步态先验 + 小幅 RL 残差，标称 `joint target = CPG(phase) + 0.1 * policy(obs)`；不要把爬楼完全交给无约束 RL。
- 地形配比：flat 10% / rough 40% / stairs 50%；楼梯高度图参数约 **80 mm 级高、200 mm 踏面宽**，对称上坡-平台-下坡，20 秒 episode。
- 奖励重点：速度跟踪、身体姿态、身体高度、机身非预期接触、动作率、关节速度/加速度、垂直速度、关节力矩、偏航跟踪；不是只奖励前进距离。
- 部署思路：教师策略可看高度扫描，学生策略只用本体感知历史窗口隐式估计地形。其 student 输入约 23 维 × 历史 10 帧：机体 up projection、上一帧 18 维动作、步态相位 sin/cos、航向误差 sin/cos。
- 评估指标值得抄：body orientation RMS、cost of transport、foot slip rate、action smoothness、stair traversal distance。

重要警戒：

- 仓库里的 `spider_ik_cpg.py` 确实实现了足端轨迹 + IK，但当前 `spider_env_cfg_*` 实际接线使用的是较简单的关节空间 tripod 振荡器，IK-CPG 文件没有真正接入训练环境；README 对此有夸大。
- zip 内 `models/*.pt` 只是 Git LFS 指针，不是可用 checkpoint。
- 仓库没有完整的实物串口/Arduino 部署实现；实物爬楼 GIF 不能当作可复现工程证据。
- 它是六足 tripod，稳定裕度远大于本仓库的四足 creep；不能直接搬步态相位和步幅。

## 研究边界

- 论文式「全膝/全肘/内膝肘」分类不能直接套到这台机器人：本机是斜向展开的蜘蛛式四足，腿有垂直偏航轴 + 髋/膝俯仰轴。
- 是否改腿型必须先在同一物理口径下做对照仿真；平地 ADAMS 结论不能替代爬楼梯接触仿真。
- 结构改动要回到 `feudal3d` 的 CAD 正本修改，再同步更新本仓库的 `--real-quad` 几何假设。
- 实物化前至少还要测：舵机连续扭矩/温升、连杆质量与质心、关节零位/方向/限位、足底摩擦、电池压降、打印件碰撞包络。

## 窄梁行走课程（beam curriculum，2026-12-03）

针对爬楼第一级台阶站不稳（单腿上阶后三足支撑侧翻，roll ~0.9 rad）：先在**窄梁**上练横向平衡，再上台阶。`flat_walk.py` 新增 beam 模式（train/record/evaluate 三个子命令通用）：

- `--beam-width W`：非零即开启窄梁。默认**高架梁**——梁顶高 `--beam-height`（默认 50 mm），脚踩空落到旁边地板还能走，但评分按 `offBeamFraction` 重罚（跨梁在地板上走是作弊解，罚 2 分）。
- `--beam-void`：**悬空梁**——梁是唯一地面，踩空直接失支坠落，彻底堵死跨梁漏洞。`xml_model` 新增 `ground=` 参数把无限平面换成盒子（`QuadSim(ground=...)`）。
- beam 模式搜索边界放宽：spread 下限 .35（脚 |x|≈0.263·spread 才能收进梁内）、speed 下限 .04、heightM 下限 .15；初值 spread 压到 .45，sigma 放大到 .1，否则全员 0.5 s 内坠落、CEM 无梯度。
- CEM 修正两处：每代注入现任冠军 `candidates[0]=best_params`；**settle 期坠落的候选不进 elite 均值**（坠崖区得分全同，均值会把搜索拖进死区）。

实测基线（spread .914 平地冠军）上 0.30 m 悬空梁 0.5 s 即坠；spread≈.4 可走但阈值窄。第一轮 10 代后（`runs/beam-void-r1.json`）：spread .355、10 s 走 .42 m、beamSupportFraction 1.0，但仍属边缘策略（另一段 rollout 会坠梁、minSupport 1），需继续训。

```powershell
# 悬空梁训练/评估/录像
.\.venv\Scripts\python.exe sim\flat_walk.py train --seconds 12 --generations 15 --population 12 --workers 4 --init sim\runs\beam-void-r1.json --beam-width 0.30 --beam-void --output sim\runs\beam-void-r2.json
.\.venv\Scripts\python.exe sim\flat_walk.py record --policy sim\runs\beam-void-r1.json --output sim\runs\beam-void-r1.mp4 --seconds 10 --beam-width 0.30 --beam-void --camera tracking
.\.venv\Scripts\python.exe sim\flat_walk.py evaluate --policy sim\runs\beam-void-r1.json --seconds 10 --beam-width 0.30 --beam-void
```

## 矮台阶盲爬（creep/IK 扩展，2026-12-01）

`sim/stair_walk.py`：实心矮台阶（默认 80 mm 高 × 200 mm 踏面 × 5 级 + 顶部平台，朝世界 -Y 上行）盲爬评估/训练/录像，复用平地 creep/IK 控制器。为爬楼对控制器做了四处改动（都在 `quad_direct.py`）：

1. **三段式摆腿轨迹**：抬腿-平移-落下（u<0.3 竖直抬起、0.3-0.55 高位平移、0.55-0.9 落下、最后 10% 静止贴地），替代原半程凸包轨迹。原轨迹脚在半程最高点、过棱边时高度不够，直接撞台阶竖板。平地验证不退化：8 s 前进 0.742 m、横漂 5 mm、minSupport 2、success=True。
2. **航向保持**（`stair_walk.walk_step`）：把机体偏航误差转成修正角速度指令。无偏航反馈时爬楼扰动会让机体甩尾 90° 侧对楼梯（录像证实），平地直走也受益。
3. **前向落点扫描**（gait 参数 `probeAheadM`，楼梯用 0.12 m）：盲爬固定步幅够不到踏板（速度慢→步幅小→落点永远差几厘米的死循环），扫描前进方向上有更高地面就把落点延进踏板内。**这是作弊感知**，相当于 spider 仓库教师的高度扫描，只用于验证运动学可行性；真盲爬需要换成接触反馈或传感器。
4. **俯仰跟随**（gait 参数 `pitchFollow`，默认关）：用支撑足前后端高度差估计坡度并压俯参考系。实验效果不稳定，暂不默认启用。

### 教训（不要再踩）

- **不要把 IK 换成机体实际位姿闭环**：推进力正来自“平滑参考系领先机体”的错位，闭环换算后支撑腿指令等于实际足位、推进力归零，平地直接瘫痪（已验证两次）。
- 竖直 z 也不能闭环：支撑力靠位置控制穿透深度产生，z 闭环是正反馈塌陷。

### 当前结论（诚实版）

前腿能踩上第一级踏板（落点扫描生效），但机体卡在竖板前**无法爬升**：前腿上阶、后腿平地时腿跨被拉到接近奇异，机体被前后腿“撑死”无法跟进，后腿又够不到踏板——典型盲爬 sprawled deadlock。CEM 搜索（`runs/stair-creep-r1/r2.json`）在步态参数空间内找不到解，说明**不是调参问题，是控制结构问题**。后续方向：重心前移/机体俯仰的主动控制、逐步上台阶的步态时序（前腿上一级→后腿跟一级）、或参考 spider 仓库加 RL 残差。

### 第二轮诊断（2026-12-01 晚）

新增可调 gait 参数（默认值保持平地行为不变）：`forwardBiasM`（落足点行进方向偏置，重心前移等效）、`refLeadM`（参考系领先钳位，默认 0.025 m）、`probeLandM`（扫描上阶后向踏板内延伸距离，默认 0.05 m）。参数扫描结论全是负面的：

- forwardBias 0/0.04/0.08/0.12、refLead 0.025/0.05/0.08、probeLand 0/0.02、probeAhead 0.12/0.18 任意组合都爬不上一级；
- **加倍舵机力矩 + 提高摩擦也爬不上**——排除硬件能力问题，确认是控制结构问题；
- 连 **40 mm 矮台阶也爬不上**，排除台阶尺寸问题。

结论：均匀相位轮转的 crawl 在原理上就无法上台阶。后腿摆动落点由“参考系+home+速度前导”决定，身体被卡住时该死推算不知道后腿需要跨上踏板，前腿则越爬越远把腿跨拉爆。需要的不是参数而是**事件驱动爬楼时序机**：

1. ADVANCE：四足支撑，只推进参考系（不迈步），机体贴近竖板；
2. FRONT_UP ×2：两条前腿分别摆上踏板，落点贴近棱边（不要往踏板深处送，减少腿跨）；
3. SHIFT：继续推进参考系把重心前移/上移，靠前腿拉后腿蹬；
4. REAR_UP ×2：后腿分别摆上踏板；
5. 循环。迈步由事件（腿跨余量、与竖板距离）触发而不是固定相位。

实现路径：在 `stair_walk.py` 层面直接下发关节 targets（绕过控制器内部步态相位），复用三段式摆动、地形扫描、median 高度适应；参考系死推算的推进作用保留。这仍然用作弊感知，只验证运动学/时序可行性；之后再换接触反馈或上 RL 残差。

### 时序机第一版实测（2026-12-01 深夜，`sim/climb_walk.py`）

已实现：ADVANCE（四足支撑+参考系推进，迈步时冻结）/STEP 分时状态机；爬升触发（足位前向扫描到竖板，前腿优先）+ 腿跨拉伸触发；落点直接从当前足位扫描（修复触发/落点扫描不一致的空踏死循环）；落点领先上限 0.2 m（前腿抢跑两级导致机体够不上的死锁已消除）；横向纠偏转向。

实测进展（对比均匀相位 crawl）：前腿能受控地踩上第一级踏板不再抢跑、机身最深进到 y=-0.29（竖板前 0.21 m）。**但仍爬不上**，剩余三个问题：

1. **侧向漂移是物理侧推不是行走偏差**：前腿在踏板上发力时反作用力把机身侧推 0.2 m+，转向纠偏拉不回来，机体斜对楼梯、单侧前腿先接触竖板、后腿横向拉爆；
2. 踏点常落在棱边上（land 0.02 调 0.04 无改善，说明瓶颈不在落点深度）；
3. 后腿跟随时序仍不对：机身没过竖板前，后腿在平地无事可做，等能扫描到竖板时腿跨已经不够。

参数扫描不敏感（改 land/speed/转向增益结果几乎一样）也佐证瓶颈是接触力学层面的稳定控制，不是时序参数。这意味着**纯规则控制器的天花板到了**：蜘蛛式四足重心高、支撑多边形小，前腿单腿上阶时三足支撑没有足够的抗扰裕度。下一步两条路：

- 加姿态反馈的规则控制：用机体实际俯仰/横滚反馈调整各腿目标高度（姿态稳定器），把侧推扰动吸收掉；
- 或直接上 RL 残差（spider 仓库路线）：creep/时序机当先验，策略学小修正，训练管线成本更高但上限更高。

```powershell
# 时序机评估/录像/调参
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe sim\climb_walk.py evaluate --policy sim\runs\climb-seq-r1.json --seconds 30
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe sim\climb_walk.py record --policy sim\runs\climb-seq-r1.json --output sim\runs\climb-seq.mp4 --seconds 30
E:\code\feudal3d\.venv-hexapod\Scripts\python.exe sim\climb_walk.py train --iterations 40 --output sim\runs\climb-seq-new.json
```

