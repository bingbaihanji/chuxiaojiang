# 楚小将 ChuxiaoJiang

中国象棋 AI 训练平台与 UCCI 引擎。使用 Python + PyTorch 做规则、数据和模型研究，通过 UCCI 协议接入外部象棋 GUI。

项目当前处于 MVP / 持续迭代阶段：规则、数据、训练、自对弈、搜索、UCCI 和 ONNX 导出的链路已经打通；模型棋力仍在早期，详见 [项目状态](#项目状态)。

## 功能

- 中国象棋规则：走法生成、将军/将死/困毙、重复局面、长将判负；
- CBL / PGN 棋谱解析、回放校验、按局划分数据集；
- 2086 维动作编码 + 19 通道特征编码；
- ResNet 双头网络（Policy + Value）；
- 监督学习、验证指标、checkpoint 版本管理；
- Alpha-Beta / PVS 搜索、持久置换表、静态搜索、时间控制；
- 自对弈数据生成、混合数据训练、镜像增强、模型晋级；
- UCCI 引擎：`info`/PV、`banmoves`、软硬时限、开局库；
- ONNX 导出：完整 policy/value 与 value-only 模型；
- 棋谱开局库构建与开局查询。

## 技术栈

| 分类 | 技术 |
| --- | --- |
| 语言 | Python 3.12 |
| 深度学习 | PyTorch 2.x（CUDA / BF16） |
| 数值与数据 | NumPy、NPZ |
| 配置 | PyYAML |
| 日志 | Loguru、TensorBoard |
| 代码质量 | Ruff |
| 推理部署 | PyTorch、ONNX Runtime（可选） |
| 外部协议 | UCCI |
| 依赖管理 | `pyproject.toml` + `uv.lock` |
| 未来优化 | C++ / pybind11 搜索加速（未实现） |

## 架构

```text
外部 GUI / CLI
      │ UCCI 文本
      ▼
protocol/ucci.py ──► protocol/engine.py
                          │
                          ▼
                     search/  ──► Evaluator Protocol
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
            network/evaluator.py                手写评估 / 开局库
            Torch / ONNX
                    │
                    ▼
             network/resnet.py

core/ + codec/：棋盘、规则、FEN/ICCS、动作编码、特征编码
data/：CBL/PGN → 校验 → 数据集
training/：监督训练 → checkpoints
selfplay/：自对弈 → NPZ → 训练
evaluation/：竞技场、Elo、晋级判定
```

依赖方向：

- `core` 不依赖 PyTorch；
- `codec` 不依赖搜索和训练；
- `search` 只通过 `Evaluator` Protocol 使用网络；
- `protocol` 只负责 UCCI 文本和线程，不感知网络实现；
- `training` / `selfplay` / `evaluation` 作为上层模块组合底层能力。

## 目录结构

```text
chuxiaojiang/
├── configs/                 YAML 实验配置
├── assets/
│   ├── action_map/         2086 动作字典、actions.bin
│   └── opening_book.json   棋谱开局库
├── data/chessmanual/       本地棋谱（CBL/PGN，需自行准备）
├── datasets/               构建产物（git 忽略）
├── checkpoints/            模型产物（git 忽略）
├── docs/                   设计与使用文档
├── logs/                   训练/评测日志（git 忽略）
├── scripts/                数据、训练、自对弈、评测、引擎入口
└── src/chuxiaojiang/
    ├── core/               规则与局面
    ├── notation/           FEN/ICCS/中文记谱
    ├── codec/              动作编码与特征编码
    ├── data/               棋谱解析、样本构建、DataLoader
    ├── network/            ResNet、Evaluator、ONNX、模型注册
    ├── search/             搜索、置换表、时间、开局库
    ├── training/           训练循环、损失、优化器、调度器
    ├── selfplay/           自对弈与样本收集
    ├── evaluation/         竞技场、Elo、晋级
    ├── protocol/           Engine API、UCCI 适配
    └── cli/                数据转换、引擎进程入口
```

## 核心 Python 文件

### 规则与编码

| 文件 | 作用 |
| --- | --- |
| `core/board.py` | 90 格棋盘、Make/Unmake、Zobrist |
| `core/move_generator.py` | 伪合法/合法着法生成 |
| `core/rule_validator.py` | 将军、将帅照面等规则检查 |
| `core/game_state.py` | 对局状态、历史、终局判定 |
| `core/repetition.py` | 三次重复与长将判定 |
| `notation/iccs.py` | ICCS/UCCI 坐标转换 |
| `notation/chinese_notation.py` | 中文记谱 |
| `codec/action_codec.py` | 2086 动作 ID 编解码与镜像 |
| `codec/feature_codec.py` | 19 通道特征编码 |

### 数据与训练

| 文件 | 作用 |
| --- | --- |
| `data/parsers/cbl.py` | CBL 解析 |
| `data/parsers/pgn.py` | PGN 解析 |
| `data/validator.py` | 逐手回放与合法性清洗 |
| `data/sample_builder.py` | 棋局 → 训练样本与镜像增强 |
| `data/dataset.py` | 按局划分、分片写出、manifest |
| `data/loader.py` | NPZ 流式读取、混合目标 collate |
| `network/resnet.py` | ResNet 双头网络 |
| `network/evaluator.py` | Torch 评估器与统一 Evaluator 接口 |
| `network/onnx_evaluator.py` | ONNX Runtime 评估器 |
| `training/trainer.py` | 训练/验证循环、AMP、checkpoint |
| `training/losses.py` | Policy CE + Value MSE |
| `training/scheduler.py` | Cosine + warmup |
| `training/checkpoint.py` | 15 字段 checkpoint 契约 |
| `network/model_registry.py` | latest / best / training 版本管理 |

### 搜索、自对弈与协议

| 文件 | 作用 |
| --- | --- |
| `search/search_engine.py` | 迭代加深、持久 TT、aspiration |
| `search/negamax.py` | Negamax + PVS |
| `search/quiescence.py` | 静态搜索 |
| `search/transposition_table.py` | 置换表与将杀分归一化 |
| `search/time_manager.py` | 软/硬时限与停止请求 |
| `search/time_control.py` | UCCI 时间参数分配 |
| `search/opening_book.py` | 开局库查询 |
| `search/leaf_evaluator.py` | 可选网络叶子评估 |
| `selfplay/selfplay_runner.py` | 一期自对弈生成 |
| `selfplay/game_runner.py` | 单局决策与样本目标 |
| `selfplay/sample_collector.py` | 自对弈 NPZ 写出 |
| `evaluation/arena.py` | 单局/红黑互换/计分 |
| `evaluation/tournament.py` | 循环赛与晋级 |
| `protocol/engine.py` | 进程内 `ChessEngine` API |
| `protocol/ucci.py` | UCCI 命令与后台搜索线程 |
| `cli/engine.py` | UCCI 进程入口（Torch/ONNX） |
| `cli/convert_data.py` | 棋谱 → 数据集 CLI |

## 配置

`configs/` 按 `default → model → training → search → selfplay` 加载；后加载文件的顶层段整段替换，**不是深合并**。

| 文件 | 作用 |
| --- | --- |
| `configs/default.yaml` | 项目、棋盘、动作、数据、训练、搜索、自对弈、评估的默认配置 |
| `configs/model.yaml` | 网络结构：通道数、残差块、policy 大小 |
| `configs/training.yaml` | batch、workers、epochs、AdamW、cosine/warmup、BF16、checkpoint 指标 |
| `configs/search.yaml` | 深度、时间、TT、静态搜索、叶子评估后端、aspiration |
| `configs/selfplay.yaml` | 对局数、随机开局、目标模式、镜像增强、验证集比例 |

常用字段：

```yaml
project.seed: 42                       # 全局随机种子
model.channels / residual_blocks       # 网络容量
data.split                             # 按局划分比例
training.batch_size / workers          # 训练资源
training.scheduler.warmup_epochs       # 学习率预热
search.evaluation_backend              # handcrafted / network
selfplay.target_mode                   # best_move / search_score_soft
selfplay.mirror_augmentation           # 自对弈镜像样本
```

> 开源/换机提示：`pyproject.toml` 的 `[tool.uv] cache-dir` 目前是作者本机绝对路径，发布前应改为 `.uv-cache` 或删除该项。

## 本地部署

要求：

- Python 3.12；
- `uv`；
- 可选 NVIDIA GPU + CUDA（CPU 也可运行推理与搜索）。

```bash
git clone <repo-url>
cd chuxiaojiang
```

使用项目内缓存，避免污染系统环境：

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

### 1. 构建数据集

把 CBL/PGN 放到 `data/chessmanual/`，然后：

```bash
python -m chuxiaojiang.cli.convert_data \
  --input data/chessmanual \
  --output datasets/processed \
  --config configs/default.yaml
```

输出 `datasets/processed/{train,validation,test}/shard_*.npz` 和 `manifest.json`。

### 2. 监督训练

```bash
python scripts/train_supervised.py \
  --data-root datasets/processed \
  --epochs 6 \
  --batch-size 256 \
  --workers 0 \
  --device cuda
```

- `workers=0` 可避免 Windows 页面文件不足导致的 WinError 1455；
- 混合自对弈数据时追加 `--extra-data-root datasets/selfplay/xxx`；
- 从旧模型继续训练使用 `--init-checkpoint` 或 `--resume`。

模型写入 `checkpoints/<checkpoint-dir>/`，checkpoint 不入库。

### 3. 自对弈

```bash
python scripts/run_selfplay.py \
  --games 100 \
  --time-ms 50 \
  --max-plies 120 \
  --opening-plies 4 \
  --target-mode best_move \
  --device cuda \
  --checkpoint checkpoints/current/current.pt \
  --output datasets/selfplay/my_run
```

单期闭环：

```bash
python scripts/run_selfplay_iteration.py --iteration 005 --games 100 ...
```

### 4. 开局库

```bash
python scripts/build_opening_book.py \
  --max-plies 16 \
  --min-count 3
```

生成 `assets/opening_book.json`；UCCI 引擎启动时自动加载。

### 5. 评测与晋级

```bash
python scripts/run_promotion.py \
  --candidate checkpoints/selfplay/iteration_005/best/best.pt \
  --current checkpoints/current/current.pt \
  --games 100 \
  --mode search
```

候选模型不会自动覆盖 current；需要胜率与置信区间达标。

### 6. UCCI 引擎

```bash
python scripts/run_ucci.py \
  --backend torch \
  --checkpoint checkpoints/beta/楚小将-beta.pt \
  --device cuda
```

安装项目后也可使用：

```bash
chuxiaojiang-engine --backend torch --device cuda
```

支持 `ucci/isready/position/go/stop/quit`、`info depth/score/nodes/nps/time/pv`、`banmoves`。

### 7. ONNX 导出

```bash
python scripts/export_onnx.py \
  --checkpoint checkpoints/beta/楚小将-beta.pt \
  --output checkpoints/onnx/beta.onnx \
  --value-only
```

输出完整 ONNX、value-only ONNX、`assets/action_map/actions.bin`。

## 验证脚本

项目未使用 pytest；以 `scripts/verify_*.py` 做人工/脚本辅助验证：

```text
verify_perft.py         规则与 Make/Unmake
verify_feature_codec.py 19 通道特征
verify_dataset.py       数据集可复现/无泄漏
verify_network.py       网络与 checkpoint
verify_training.py      训练配置与产物
verify_search.py        搜索、TT、长将、NN 叶子
verify_arena.py         竞技场与 Elo
verify_selfplay.py      自对弈与混合目标
verify_ucci.py          UCCI/stop/info/banmoves
verify_onnx.py          Torch/ONNX 对齐
```

## 项目状态

已实现：

- 规则、数据、ResNet、监督训练、Alpha-Beta/PVS、持久 TT；
- 自对弈数据闭环、镜像增强、混合数据训练；
- UCCI 引擎、`info`/PV、`banmoves`、软硬时限；
- ONNX 导出与 Python 推理对齐；
- 开局库与棋谱统计。

尚未完成/仍早期：

- 模型棋力仍处早期，当前模型尚未形成稳定晋级；
- 自对弈规模较小，强化学习闭环刚打通；
- 竞赛级规则细则（如“一将一闲”、60 回合自然限着）仍可继续完善；
- C++ 原生搜索与 C++ ONNX 推理尚未实现（计划中）；
- 仓库不附带训练数据、棋谱版权素材或模型 checkpoint。

详细路线见 `docs/02-开发路线图.md`，使用说明见 `docs/08-项目使用说明.md`，ONNX/C++ 方案见 `docs/09-ONNX部署与C++接入.md`。

## 文档

| 文档 | 内容 |
| --- | --- |
| `docs/01-环境搭建.md` | Python/uv/CUDA 环境 |
| `docs/02-开发路线图.md` | 阶段目标与历史结果 |
| `docs/03-数据规范.md` | 棋谱格式、清洗、划分 |
| `docs/04-开发约定.md` | 模块依赖与 checkpoint 契约 |
| `docs/05-引擎接口与协议.md` | Engine API、UCCI、ONNX |
| `docs/06-Pikafish架构借鉴.md` | Pikafish 对比与取舍 |
| `docs/07-beta模型与GUI接入.md` | beta 模型与 GUI 接入记录 |
| `docs/08-项目使用说明.md` | 训练、自对弈、UCCI 使用 |
| `docs/09-ONNX部署与C++接入.md` | ONNX 契约与 C++ 方案 |

## 数据与许可

- `data/chessmanual/` 的 CBL/PGN 棋谱、`assets/` 中来自第三方素材的文件，请自行确认版权与再分发许可；
- 代码开源前请补充 `LICENSE` 文件，并确认棋谱/模型的授权；
- 模型 checkpoint 不随仓库分发，需按本文流程自行训练或另行提供下载。
