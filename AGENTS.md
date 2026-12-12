# AGENTS.md

本仓库是四足蜘蛛机器人爬楼梯专用研究仓库，主仓库路径：`E:\code\quadruped-stairs`。

## 边界

- 这里放爬楼仿真、步态/形态搜索、训练种子和评估结论。
- 四足结构 CAD 正本在 `feudal3d` 仓库 `examples/quadruped/quadruped.f3d.json`；不要在本仓库复制一份 CAD 当正本。
- `sim/train_stairs.py` 仍保留六足/八肢对照能力，因为 `--real-quad` 共用这套 StairEnv；不要因为仓库名叫四足就删掉对照路径。
- `sim/runs/` 是本地训练输出，已 gitignore；不要提交 mp4、成批训练 JSON、MuJoCo 日志。长期有用的冠军策略放 `seeds/` 并在 README 写明工况和指标。
- 录像不要放 E 盘。`sim/video_sink.py` 的 `place_video()` 把 mp4 写到 `H:\video\quadruped-stairs\`（没有 H 盘就用 `G:\video`）。同一目录 mp4 合计超过 8 GB 就删最旧的。新的出片入口要走它。

## 安装与自验

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r sim\requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s sim -p test_stair_models.py -v
```

本机可复用 `E:\code\feudal3d\.venv-hexapod\Scripts\python.exe`。2026-12-01 抽库时 12 个 `test_stair_models.py` 回归测试已通过。

## 常用命令

平地 creep 行走评估/录像/续训（平地不要用 `train_stairs.py --method sine` 当最终步态；它容易学出弹跳）：

```powershell
.\.venv\Scripts\python.exe sim\flat_walk.py evaluate --policy seeds\flat-creep-walk.json --seconds 8
.\.venv\Scripts\python.exe sim\flat_walk.py record --policy seeds\flat-creep-walk.json --output sim\runs\flat-creep-walk.mp4 --seconds 8 --camera fixed
.\.venv\Scripts\python.exe sim\flat_walk.py train --seconds 8 --generations 5 --population 12 --workers 6 --output sim\runs\flat-creep-new.json
```

实物四足几何接力续训：

```powershell
.\.venv\Scripts\python.exe sim\autopilot_realquad.py
```

理想化四足对照：

```powershell
.\.venv\Scripts\python.exe sim\autopilot_quad.py
```

## 结果表述纪律

- `peak_climb_m` / `best_reach` 是训练 rollout 内指标，不等于独立评估成功，更不等于实物能爬。
- 说“通过/成功”必须同时说明：台阶高、踏面、镂空缝、评估时长、成功率、是否独立扰动、是否只是仿真。
- 实物四足 `--real-quad` 与理想化 `quad4`、8 舵机 `quadruped_stairs.py` 是三种不同模型，结论不得互相套。
- 修改模型/控制器指纹后必须重训或至少重评，不要沿用旧策略成功率。

## 提交规则（用户 2026-12-01 明确）

本仓库是探索性研究仓库，大量迭代没有成果。**不要主动 git commit/push**，即使用户说 OK / 验收通过也不推；只有用户明确说「提交」时才提交推送。主仓库全局规则里的自动 push 约定不适用于本仓库。
