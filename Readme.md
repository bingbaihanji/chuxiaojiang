# 楚小将 ChuxiaoJiang

楚小将是一个用于训练、分析和对弈中国象棋 AI 的 Python 项目。它把 CBL/PGN 棋谱和模型自对弈产生的棋谱转换为统一数据集，训练 Policy/Value 双头 ResNet，并导出 ONNX 模型供外部程序使用。

项目包含 UCCI 引擎入口；GUI 端是独立的 C++ 项目，本仓库只负责训练、搜索和导出模型包，不修改 GUI 代码。

## 你能用它做什么

- 导入自己的 CBL / PGN 棋谱，校验合法性并构建训练数据集。
- 用历史棋谱训练初始 Policy/Value 模型。
- 使用当前模型进行网络叶节点搜索自对弈，生成新的训练棋谱。
- 混合历史棋谱与最近自对弈数据继续训练候选模型。
- 让候选模型与当前模型竞技；通过统计门槛后再人工推进当前模型。
- 导出包含 ONNX、动作表和完整性 manifest 的模型包。

## 训练逻辑

训练数据的本质都是下面的监督样本：

```text
局面特征 (19 x 10 x 9)
        -> Policy 标签：该局面应走的着法或搜索得到的着法分布
        -> Value 标签：当前走子方最终胜/和/负，取值 +1 / 0 / -1
```

数据有两种来源：

| 来源 | 着法标签 | Value 标签 | 作用 |
| --- | --- | --- | --- |
| 历史棋谱 | 人类/赛事棋谱实际下一着 | 棋谱最终结果 | 让模型学习基本布局、常见走法和人类棋风 |
| 自对弈棋谱 | 当前模型搜索得到的最佳着或软分布 | 自对弈终局结果 | 让模型逐步适应自身搜索方式和当前棋力 |

完整闭环如下：

```text
自己的 CBL/PGN 棋谱
        |
        v
数据转换、去重、合法性回放、训练/验证/测试切分
        |
        v
监督训练 -> 初始模型 current.pt
        |
        v
网络叶节点搜索自对弈 -> 新的自对弈棋谱数据
        |
        v
历史棋谱 + 本轮/历史自对弈数据 -> 候选模型 latest.pt
        |
        v
候选模型 vs 当前模型的固定开局、双方换色竞技
        |
        +-- 未达到统计门槛：保留记录，不替换 current.pt
        |
        +-- 达到统计门槛：人工确认后更新 current.pt，进入下一轮
```

`best.pt` 是离线验证指标最优的训练期快照；真正决定模型能否晋级的是竞技结果，而不是单纯的 Top-1 准确率。

## 环境与拉取项目

要求：

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- 可选 NVIDIA GPU + CUDA；CPU 也可以运行，但自对弈和训练会更慢

```bash
git clone <repo-url>
cd chuxiaojiang
```

Linux/macOS：

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync
```

Windows PowerShell：

```powershell
$env:UV_PYTHON_INSTALL_DIR="$PWD\.uv-python"
$env:UV_CACHE_DIR="$PWD\.uv-cache"
uv sync
```

导出或校验 ONNX 时安装可选依赖：

```bash
uv sync --extra onnx
```

以下命令均建议使用 `uv run python`，确保使用项目锁定的 Python 环境与依赖。

## 目录说明

```text
chuxiaojiang/
|-- configs/                 配置文件
|-- data/chessmanual/        放入自己的 CBL / PGN 原始棋谱
|-- datasets/processed/      转换后的历史棋谱数据集
|-- datasets/selfplay/       每轮自对弈生成的数据集与 pool.json
|-- checkpoints/             latest、best、历史训练和自对弈候选模型
|-- target/                  可交付给 GUI 或其他 ONNX Runtime 程序的模型包
|-- assets/action_map/       冻结的 2086 维动作字典
|-- scripts/                 数据、训练、自对弈、竞技、导出和验证入口
`-- src/chuxiaojiang/        核心实现
```

`datasets/`、`checkpoints/`、`logs/` 和自己的原始棋谱通常不应提交到仓库。

## 配置方法

配置按以下顺序加载：

```text
configs/default.yaml
    -> configs/model.yaml
    -> configs/training.yaml
    -> configs/search.yaml
    -> configs/selfplay.yaml
```

后四个文件中出现的顶层段会整体替换 `default.yaml` 中同名段。因此修改模型结构时同时检查 `default.yaml` 和 `model.yaml`；修改训练参数时以 `training.yaml` 为准。

每个字段已在 YAML 文件中写有中文注释。实际最常需要修改的是：

| 目的 | 配置位置 | 建议 |
| --- | --- | --- |
| 改模型大小 | `model.channels`、`model.residual_blocks` | 初期保持 `128/6`；确认数据和竞技闭环稳定后再做对比实验 |
| 改显存占用 | `training.batch_size`、`training.workers` | 显存不足先降低 batch；Windows 出现内存映射问题时将 workers 设为 `0` |
| 改训练时长 | `training.epochs`、学习率和 scheduler | 每次只改一个变量，保留 checkpoint 和竞技结果以便比较 |
| 改搜索强度 | `search.max_depth`、`time_limit_ms`、TT 大小 | 自对弈、竞技和部署应分别按用途设置 |
| 启用网络 Value | `search.evaluation_backend`、`selfplay.evaluation_backend` | 推荐保持 `network`，让 Value Head 真正参与自对弈和竞技 |
| 改自对弈标签 | `selfplay.target_mode` | 初期使用 `best_move`；搜索稳定后可实验 `search_score_soft` |
| 保留历史自对弈 | `selfplay_pool.history_runs`、`history_repeat` | 默认混入最近 3 个 run；数据量很大时按磁盘和训练时长调小 |

不要随意修改以下契约字段：

- `model.input_channels`：必须与 19 通道 `FeatureCodec` 对应。
- `model.policy_size`、`action.size`、动作字典哈希：必须与 `assets/action_map/` 和 GUI 使用的 `actions.bin` 一致。
- 动作字典或特征编码变化时，旧数据集、checkpoint 和 ONNX 包不能与新版本混用。

## 用自己的棋谱训练第一个模型

### 1. 准备棋谱

将自己的 `.cbl`、`.pgn` 文件放到任意目录。例如：

```text
data/chessmanual/
|-- tournament_2024.cbl
|-- club_games.pgn
`-- archive/
    `-- older_games.pgn
```

转换器会递归读取目录。棋谱必须是合法中国象棋对局；转换时会回放每一步，隔离非法局面和非法着法，并在 manifest 中记录失败原因。

请只使用自己拥有训练和再分发权限的数据。项目代码采用 MIT License，但棋谱、赛事资料和模型权重的版权不由代码许可证自动覆盖。

### 2. 转换为数据集

```powershell
uv run python -m chuxiaojiang.cli.convert_data `
  --input data/chessmanual `
  --output datasets/processed `
  --config configs/default.yaml
```

输出结构：

```text
datasets/processed/
|-- train/shard_*.npz
|-- validation/shard_*.npz
|-- test/shard_*.npz
`-- manifest.json
```

`manifest.json` 记录动作字典哈希、特征版本、数据切分、分片哈希、来源和解析失败信息。训练前不要手工修改其中任何内容。

### 3. 监督训练

先根据显存调整 `configs/training.yaml` 的 `batch_size`、`workers`、`epochs`，再启动：

```powershell
uv run python scripts/train_supervised.py `
  --data-root datasets/processed `
  --epochs 100 `
  --batch-size 256 `
  --workers 0 `
  --device cuda
```

CPU 示例：

```powershell
uv run python scripts/train_supervised.py `
  --data-root datasets/processed `
  --epochs 10 `
  --batch-size 32 `
  --workers 0 `
  --device cpu
```

训练产物位于 `checkpoints/`：

```text
checkpoints/
|-- latest/latest.pt           每个 epoch 原子更新的最新模型
|-- best/best.pt               离线验证指标最优的模型
`-- training/epoch_XXXX.pt     周期保存的历史模型
```

首次训练完成后，选择一个确认可用的模型作为自对弈当前模型。PowerShell 示例：

```powershell
New-Item -ItemType Directory -Force checkpoints/current
Copy-Item checkpoints/best/best.pt checkpoints/current/current.pt
```

后续只有在竞技报告显示 `promote: true` 时，才建议用同样方式将候选模型更新为 `checkpoints/current/current.pt`。

## 自对弈与迭代训练

### 只生成自对弈数据

下面命令用当前模型生成数据，但不训练候选模型：

```powershell
uv run python scripts/run_selfplay.py `
  --games 100 `
  --time-ms 50 `
  --max-depth 8 `
  --max-plies 120 `
  --target-mode best_move `
  --device cuda `
  --checkpoint checkpoints/current/current.pt `
  --output datasets/selfplay/manual_run
```

`best_move` 将搜索最佳着作为硬 Policy 标签。`search_score_soft` 会保存合法根节点着法的搜索分数分布，数据更大、生成更慢，建议在基本闭环稳定后再使用。

### 推荐：运行完整单轮闭环

下例生成 500 局自对弈、混合自己的历史棋谱训练一轮候选模型，并进行网络叶节点竞技：

```powershell
uv run python scripts/run_selfplay_iteration.py `
  --iteration 001 `
  --games 500 `
  --time-ms 100 `
  --max-depth 8 `
  --max-plies 120 `
  --device cuda `
  --batch-size 128 `
  --train-epochs 1 `
  --extra-data-root datasets/processed `
  --promotion-mode search `
  --promotion-games 400 `
  --promotion-time-ms 300
```

这一轮会：

1. 使用 `checkpoints/current/current.pt` 进行 500 局自对弈。
2. 写入 `datasets/selfplay/iteration_001/`，并记录模型 SHA-256、搜索配置和数据 manifest。
3. 自动登记 `datasets/selfplay/pool.json`，训练时按 `selfplay_pool` 配置混入近期历史自对弈 run。
4. 使用本轮自对弈数据、`datasets/processed` 中的历史棋谱和历史自对弈数据训练候选模型。
5. 将候选 `checkpoints/selfplay/iteration_001/latest/latest.pt` 与当前模型进行双方换色竞技。
6. 写出 `logs/selfplay/iteration_001.json` 和竞技报告；不会自动覆盖 `current.pt`。

下一轮应使用未占用的编号，例如 `--iteration 002`。脚本会拒绝覆盖已有的自对弈数据或候选目录。

仅想检查自对弈和训练流程、暂时跳过竞技时可加入：

```text
--skip-promotion
```

### 如何判断候选是否晋级

竞技报告会包含 `promote`、得分率和 Wilson 置信区间。只有 `promote: true` 才表示候选在固定开局、双方换色条件下达到当前统计门槛。

例如报告为真后，人工更新 current：

```powershell
Copy-Item checkpoints/selfplay/iteration_001/latest/latest.pt `
  checkpoints/current/current.pt -Force
```

保留旧 checkpoint 和报告，便于回退与复盘。不要仅因 `best.pt` 的验证 Top-1 更高就替换 current。

## 单独竞技与基准

手动比较两个 checkpoint：

```powershell
uv run python scripts/run_promotion.py `
  --candidate checkpoints/selfplay/iteration_001/latest/latest.pt `
  --current checkpoints/current/current.pt `
  --mode search `
  --evaluation-backend network `
  --games 400 `
  --time-ms 300 `
  --device cuda
```

`--mode search --evaluation-backend network` 很重要：这会让双方都使用 Policy 排序和 Value Head 叶节点估值；`policy` 模式只能比较走法概率，不能完整反映搜索棋力。

可用下列指标观察训练是否健康：

- `val_top1` / `val_policy_loss`：棋谱下一着拟合情况。
- `val_value_mae`：Value 预测误差。
- `val_value_brier`、`val_value_ece`：Value 转为胜率后的概率校准情况。
- 竞技报告中的 `score_rate`、置信区间和 `promote`：实际候选是否优于当前模型。
- 自对弈和搜索日志中的深度、节点数、耗时与 TT 命中数：搜索吞吐和配置是否合理。

## 导出 ONNX 模型包

安装 ONNX 依赖后，将当前或指定 checkpoint 打包到 `target/`：

```powershell
uv sync --extra onnx
uv run python package.py --checkpoint checkpoints/current/current.pt --output-dir target
```

模型包包含：

```text
target/
|-- model.onnx          Policy + Value 模型
|-- model_value.onnx    Value-only 模型（默认生成）
|-- actions.bin         2086 维动作表
|-- manifest.json       特征版本、动作字典哈希和所有文件 SHA-256
`-- README.txt          部署说明
```

导出后校验包完整性和真实 ONNX 推理：

```powershell
uv run python scripts/verify_model_package.py --package-dir target
```

外部 ONNX Runtime 程序应同时读取 `manifest.json` 和 `actions.bin`，并拒绝特征版本、动作字典哈希或文件 SHA-256 不一致的包。

## UCCI 引擎入口

使用 PyTorch checkpoint：

```powershell
uv run python scripts/run_ucci.py `
  --backend torch `
  --checkpoint checkpoints/current/current.pt `
  --device cuda
```

安装项目后也可使用：

```bash
chuxiaojiang-engine --backend torch --device cuda
```

支持 `ucci`、`isready`、`position`、`go`、`stop`、`quit`、`banmoves`，并输出 `info depth/score/nodes/nps/time/pv`。

## 常用验证命令

```powershell
uv run python scripts/verify_perft.py --games 20
uv run python scripts/verify_feature_codec.py
uv run python scripts/verify_action_coverage.py
uv run python scripts/verify_dataset.py
uv run python scripts/verify_training.py
uv run python scripts/verify_search.py
uv run python scripts/verify_selfplay.py
uv run python scripts/verify_selfplay_pool.py
uv run python scripts/verify_ucci.py
uv run python scripts/verify_model_package.py --package-dir target
```

## 项目边界与当前状态

- `core/` 与 `codec/` 不依赖 PyTorch，负责棋规、FEN/ICCS、动作与特征契约。
- `training/` 负责训练、验证和 checkpoint；`selfplay/` 负责生成新的训练棋谱；`evaluation/` 负责竞技和晋级统计。
- `search/` 通过统一 Evaluator 接口使用 Torch 或 ONNX 模型。
- 当前实现是 Python Alpha-Beta/PVS + Policy/Value 网络，适合研究、训练闭环和功能验证；大规模自对弈前应先用固定基准与竞技报告确认每项改动的收益。
- 仓库不附带训练数据、赛事棋谱或 checkpoint；请自行确认数据和模型的使用权。

## 许可证

项目代码采用 [MIT License](LICENSE)。第三方棋谱、模型权重和赛事资料的许可证需要分别遵守。
