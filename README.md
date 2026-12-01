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
| `sim/test_stair_models.py` | 物理/运动学/控制器回归测试 |
| `seeds/` | 续训种子策略；不让大体积 `runs/` 进库 |
| `sim/results/250mm-open-180mm-policy-20261104.json` | 六足 250 mm 镂空台阶历史基线，主要供回归测试复现 |

## 当前种子状态（2026-12-01 整理）

| 种子 | 含义 | 记录指标 | 注意 |
|---|---|---:|---|
| `seeds/quadreal-r1445.json` | 实物几何接力最新点 | 训练内 best reach 0.386 m；独立评估成功率 0 | 用于延续 `quadreal` 搜索链，不代表最佳表现 |
| `seeds/quadreal-r1187.json` | 实物几何历史较高 reach | 训练内 peak climb 0.644 m | 不是完整爬楼成功；仍需复核是否与最新物理惩罚口径一致 |
| `seeds/quad4-r23.json` | 理想化四足对照 | 训练内 peak climb 0.789 m | 腿长/质量/配重偏离实物，不能外推 |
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

## 研究边界

- 论文式「全膝/全肘/内膝肘」分类不能直接套到这台机器人：本机是斜向展开的蜘蛛式四足，腿有垂直偏航轴 + 髋/膝俯仰轴。
- 是否改腿型必须先在同一物理口径下做对照仿真；平地 ADAMS 结论不能替代爬楼梯接触仿真。
- 结构改动要回到 `feudal3d` 的 CAD 正本修改，再同步更新本仓库的 `--real-quad` 几何假设。
- 实物化前至少还要测：舵机连续扭矩/温升、连杆质量与质心、关节零位/方向/限位、足底摩擦、电池压降、打印件碰撞包络。
