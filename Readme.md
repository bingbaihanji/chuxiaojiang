# 楚小将（ChuxiaoJiang）中国象棋 AI 架构设计

**版本 V1.0 · Python + PyTorch · 深度学习 + 经典搜索 · 支持棋谱学习、监督训练、自对弈、人机对弈**

---

## 一、项目定位

楚小将是一个完整的中国象棋 AI 研究与训练平台，核心能力包括：

1. 完整规则与合法着法生成
2. CBL / PGN 棋谱解析与清洗（XQF/CBR 延后，有数据需求再做）
3. 人类棋谱监督学习
4. ResNet 双头网络（Policy + Value）
5. Alpha-Beta 系列搜索增强战术能力
6. 自对弈与专家迭代持续提升棋力
7. UCCI 协议接入第三方 GUI
8. 棋力评估、模型版本管理、训练记录

**设计原则**：规则引擎、神经网络、搜索引擎、训练系统相互解耦。规则层不依赖 PyTorch，搜索层不依赖训练框架，网络推理通过统一接口接入搜索。

---

## 二、技术栈

| 分类 | 技术 | 用途 |
| --- | --- | --- |
| 语言 | Python 3.12 | 主开发环境 |
| 深度学习 | PyTorch 2.x | 训练与推理 |
| 数值计算 | NumPy | 特征与数据处理 |
| 数据格式 | NPZ / NumPy memmap / Parquet | 训练样本分片 |
| 配置 | PyYAML | 实验配置 |
| 日志 | Loguru / logging | 训练与搜索日志 |
| 可视化 | TensorBoard | Loss、准确率、Elo 曲线 |
| 测试 | pytest + Hypothesis | 规则、属性、回归测试 |
| 代码质量 | Ruff | 格式化与静态检查 |
| 性能优化 | C++17/20 + pybind11 | 后续搜索核心加速 |
| 推理部署 | ONNX Runtime | 可选推理后端 |
| 外部协议 | UCCI（原生），UCI（兼容层） | 接入象棋 GUI |
| 依赖管理 | pyproject.toml + uv.lock | 固定版本 |

依赖版本必须锁定，CUDA 版本按官方安装矩阵与显卡驱动匹配。

---

## 三、系统架构总览

```
┌──────────────────────────────────────────────┐
│              Application Layer                │
│      UCCI Adapter · Engine API · CLI          │
└───────────────────┬──────────────────────────┘
                    │
┌───────────────────▼──────────────────────────┐
│              Search Engine                    │
│  Negamax · Alpha-Beta · PVS · TT · Quiescence │
│  Move Ordering (NN + Heuristic)               │
└───────────────────┬──────────────────────────┘
                    │ Evaluator 接口
┌───────────────────▼──────────────────────────┐
│           Neural Network (ResNet)             │
│       Policy Head · Value Head                │
└───────────────────┬──────────────────────────┘
                    │
┌───────────────────▼──────────────────────────┐
│              Game Core & Codec                │
│  Board · MoveGen · Rules · ActionCodec        │
│  FeatureCodec · Zobrist · FEN · ICCS          │
└───────────────────┬──────────────────────────┘
                    │
┌───────────────────▼──────────────────────────┐
│              Data Pipeline                    │
│  CBL/PGN Parser · GameRecord · Dataset        │
└──────────────────────────────────────────────┘

         Training / Self-Play / Evaluation
         作为横切模块，调用上述能力
```

*图注：Search 框中 PVS 为后续项。

**依赖方向（自上而下）**：
- `core` 不依赖 `torch`
- `codec` 不依赖搜索算法
- `network` 不依赖 UCCI
- `search` 通过 `Evaluator` 接口调用网络
- `training` 不修改规则引擎
- `protocol` 仅做外部命令转换

---

## 四、核心模块设计

### 4.1 Game Core（规则引擎）

项目最重要基础模块，自研实现，第三方库仅作参考与数据辅助。

**棋盘表示**：一维数组 90 格（9 列 × 10 行）。

```
BOARD_FILES = 9
BOARD_RANKS = 10
BOARD_SIZE = 90

def square_index(file: int, rank: int) -> int: return rank * 9 + file
def square_file(index: int) -> int: return index % 9
def square_rank(index: int) -> int: return index // 9
```

**棋子编码**（正负号区分颜色，简化判断）：

| 值 | 棋子 | 值 | 棋子 |
| --- | --- | --- | --- |
| 0 | 空 | -1 | 黑将 |
| 1 | 红帅 | -2 | 黑士 |
| 2 | 红仕 | -3 | 黑象 |
| 3 | 红相 | -4 | 黑马 |
| 4 | 红马 | -5 | 黑车 |
| 5 | 红车 | -6 | 黑炮 |
| 6 | 红炮 | -7 | 黑卒 |
| 7 | 红兵 | | |

**BoardState 必须包含**：`squares`、`side_to_move`、`halfmove_clock`、`fullmove_number`、`zobrist_key`。搜索状态额外维护历史局面哈希、重复计数、连续将军、着法历史。

**坐标系统一**：内部索引、FEN、ICCS 三种坐标必须在一个模块统一定义，禁止各处自行转换。

**Move 对象**：`from_sq`、`to_sq` 两个整数，frozen dataclass。外部转换时再生成 ICCS 字符串（如 `h2e2`）。

**规则覆盖**：帅/将九宫、仕斜行、相田字塞眼不过河、马蹩腿、车直线、炮架、兵过河横移；将帅照面、不能自送将、将死、困毙、长将、重复局面、终局判定。

**终局与循环规则（MVP）**：三次重复局面判和；循环局面中全程将军的一方（长将）判负；"一将一闲"等细则后续按竞赛规则细化。终局标签回放与训练数据生成时同步使用该规则。

**增量走法**：必须实现 `make_move → undo_state`、`unmake_move`，禁止每次复制整盘。

```
@dataclass(slots=True)
class UndoState:
    moved_piece: int
    captured_piece: int
    prev_side: int
    prev_zobrist: int
    prev_halfmove: int
    prev_fullmove: int
```

**Game Core 子模块**：

```
core/
├── board.py          # 棋盘与状态
├── piece.py          # 棋子编码
├── move.py           # Move 对象
├── move_generator.py # 合法着法生成
├── rule_validator.py # 规则校验
├── repetition.py     # 重复局面/长将
├── zobrist.py        # 哈希
├── fen.py            # FEN 解析/序列化
├── game_state.py     # 对局状态
└── perft.py          # Perft 基准统计
```

---

### 4.2 Action Codec（动作编码）

动作空间独立于规则引擎，采用**全局 UCCI 动作字典**方案（已验证：全兵种几何并集恰 2086 维、覆盖全部合法着法、180° 镜像封闭）。

```
class ActionCodec:
    def encode(self, move: Move) -> int: ...
    def decode(self, action_id: int) -> Move: ...
    def get_action_size(self) -> int: ...
```

**要求**：动作 ID 唯一、编解码可逆、合法动作可被规则层过滤、版本固定不可静默变化、模型必须记录字典版本；镜像映射：必须提供 `mirror(action_id)`，供 180° 旋转+换色数据增强使用。

**字典构建流程**：
1. 统一 ICCS 坐标
2. 构建全局候选动作集合
3. 规则覆盖验证（所有合法走法必须可被编码）
4. 去重并稳定排序
5. 固定字典文件 + SHA-256

```
assets/action_map/actions.json
{
  "version": 1,
  "format": "xiangqi-action-v1",
  "size": 2086,
  "coordinate_system": "ICCS",
  "sha256": "...",
  "actions": [...]
}
```

**若字典无法证明覆盖全部合法走法**，切换为 50×90 起点+方向动作平面（4500 维）。

**合法动作 Mask**：网络输出 logits 后必须掩码非法动作再 softmax。训练与推理使用同一编码版本，自对弈数据保存合法 mask 以避免重生成时编码不一致。

---

### 4.3 Feature Codec（特征编码）

输入张量形状 `(B, C, 10, 9)`。MVP 采用 **19 通道**，棋子通道按**当前走子方视角**排列（消除红黑对称学习负担）。

| 通道 | 内容 |
| --- | --- |
| 0–6 | 当前走子方 7 种棋子（One-Hot） |
| 7–13 | 对手 7 种棋子（One-Hot） |
| 14 | 走子方（全局常量） |
| 15 | 半回合计数（min(halfmove_clock, 120) / 120.0） |
| 16 | 当前是否被将军 |
| 17 | 上一步起点（One-Hot） |
| 18 | 上一步终点（One-Hot） |

历史信息（最近 2–4 局面、重复次数、连续将军）在 V1 基线建立后通过消融实验决定是否扩展。

---

### 4.4 Neural Network（ResNet 双头）

| 参数 | MVP 值 |
| --- | --- |
| 输入通道 | 19 |
| 隐藏通道 | 128 |
| ResBlock | 6 |
| 卷积核 | 3×3 |
| 激活 | ReLU |
| 归一化 | BatchNorm2d |
| Policy 输出 | 2086（动作字典已验证覆盖） |
| Value 输出 | 1（tanh） |

后续实验档位：128×6 → 128×12 → 256×12 → 256×19。

**结构原型**：

```python
class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)

class PolicyValueNet(nn.Module):
    def __init__(self, in_ch=19, ch=128, blocks=6, policy_size=2086):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.backbone = nn.Sequential(*[ResidualBlock(ch) for _ in range(blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(ch, 2, 1), nn.ReLU(inplace=True), nn.Flatten(),
            nn.Linear(2 * 90, policy_size))
        self.value_head = nn.Sequential(
            nn.Conv2d(ch, 1, 1), nn.ReLU(inplace=True), nn.Flatten(),
            nn.Linear(90, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 1), nn.Tanh())

    def forward(self, x):
        x = self.backbone(self.stem(x))
        return self.policy_head(x), self.value_head(x).squeeze(-1)
```

**Value 视角（必须统一）**：始终表示**当前走子方的最终结果预测**：`+1` 当前方胜、`0` 和、`-1` 当前方负。训练标签必须按走子方视角转换：

| 终局 | 红走棋时 | 黑走棋时 |
| --- | --- | --- |
| 红胜 | +1 | -1 |
| 黑胜 | -1 | +1 |
| 和棋 | 0 | 0 |

**损失函数**：

```
L = λ_p·L_policy + λ_v·L_value + λ_r·L_reg
L_policy = -Σ π(a|s)·log p(a|s)
L_value  = (v - z)²
L_reg    = Σ θ²
```

初始配置：`policy_weight=1.0, value_weight=1.0, weight_decay=1e-4`。策略标签须区分来源：人类着法 One-Hot、专家多着法软标签、搜索分布，不得混用而不标注。

---

### 4.5 Search Engine（搜索引擎）

主路线采用 **Negamax + Alpha-Beta**，可解释、可调试、战术精度高。

| 算法 | 优先级 |
| --- | --- |
| Negamax | 必须 |
| Alpha-Beta | 必须 |
| 迭代加深 | 必须 |
| 置换表 (Zobrist) | 必须 |
| 着法排序 | 必须 |
| 静态搜索 (Quiescence) | 必须 |
| PVS + 窄窗口 | 已完成（Python） |
| Null Move / LMR | 后续 |
| MCTS | 研究分支 |

**搜索评分**：统一 Centipawn，始终为当前走子方视角：`走子方优 +300 / 均势 0 / 必胜 +MATE`（正分=走子方占优）。网络价值 `v∈[-1,1]` 映射为 `Score_NN = V_scale · v`（`V_scale` 初始 1000，需通过数据校准）。

**混合评估**：

```
Eval(s) = α·Eval_NN(s) + (1-α)·Eval_Hand(s)
```

传统评估含棋子价值、位置、过河兵、将帅安全、机动性、子力协调、威胁关系。`α` 初始 0.7，通过实验确定。网络与手工评估都必须统一为当前走子方视角。

当前 `SearchConfig.evaluation_backend` 只提供 `handcrafted` 与 `network` 两种互斥后端，α 混合尚未接线；`network` 默认关闭，避免未校准 value 压低自对弈生成速度。

**验证顺序**：先用手工评估验证搜索正确性 → NN 仅做着法排序 → 可选 NN 叶子评估（已接线，默认关闭）→ 混合评估（后续）→ C++ 迁移。

**着法排序优先级**：

```
TT Best Move → Winning Captures → Checking Moves
→ NN Policy → Killer Moves → History Heuristic → Others
```

**置换表**：由 `SearchEngine` 跨多次搜索持有，避免每步新开表；当前按 key 直接映射、同 key 深层优先，尚未引入 generation 淘汰/hashfull。需继续处理哈希冲突、Mate 距离归一化、多局面隔离与长期内存上限。

**搜索增强（2026-12-02 已落地）**：PVS、深度 3 起的 aspiration window、软/硬时间分层（`search/time_control.py`）、可选网络叶子评估（`search/leaf_evaluator.py`，value-only 前向 + LRU 缓存）。自对弈通过 `full_root_scores=True` 保留完整根节点分值，不启用根节点窄窗口。默认仍用手工评估。

**静态搜索**：叶节点仅扩展吃子、应将等强制着法，设最大延伸深度防失控。

**GPU 推理策略分阶段**：

| 阶段 | 方式 |
| --- | --- |
| MVP | PyTorch 单局面推理 |
| 优化 | ONNX Runtime CPU 推理 |
| 进阶 | 搜索调度器批量 GPU 推理 |
| 高性能 | C++ 搜索 + 独立推理服务 |

Pikafish 的 NNUE 增量累加器是推理优化的上限方向，但其完整特征/网络/训练管线尚未引入；当前用“value-only 前向 + 静态评估缓存”做等价架构位，详见 `docs/06-Pikafish架构借鉴.md`。
Alpha-Beta 深度优先，天然难批量；若需大量 GPU 批处理，应评估 MCTS 而非牺牲剪枝效率。

**统一评估接口**（搜索层只依赖此 Protocol）：

```python
class Evaluator(Protocol):
    def evaluate(self, features: np.ndarray,
                 legal_actions: list[int]) -> tuple[np.ndarray, float]:
        """returns: (policy 归一化概率, 当前走子方视角 value)"""

    def evaluate_value(self, features: np.ndarray) -> float:
        """只返回当前走子方视角 value，供搜索叶子评估复用"""
```

实现可替换为 `TorchEvaluator / ONNXEvaluator / RandomEvaluator / MockEvaluator`。

**时间控制**：支持固定时间、固定深度、固定节点、剩余时间+增量、停止搜索。迭代加深始终保存上一轮完整结果，超时返回已完成最佳着法。

---

### 4.6 Data Pipeline（数据管道）

**支持格式**：CBL（第一阶段）、PGN（第一阶段）、XQF/CBR（有数据需求再做）、Self-Play（第三阶段）。统一转换为内部 `GameRecord`。

```python
@dataclass
class GameRecord:
    game_id: str
    source: str            # 顶层目录名：专辑/赛事/五羊杯/联网/古谱/专著/残局/开局/其他
    format: str            # "cbl" / "pgn"
    file_path: str         # 相对 data/chessmanual 的 POSIX 路径
    initial_fen: str
    moves: list[str]
    result: str            # 1-0 / 0-1 / 1/2-1/2 / *
    red_player: str | None
    black_player: str | None
    event: str | None
    date: str | None
```

**处理流程**：

```
CBL/PGN（XQF/CBR 延后） → Parser → GameRecord → FEN 解析 → 逐步回放
→ 规则合法性验证 → 有效? 
  否: 记录异常并隔离
  是: 提取局面+着法+结果 → Action 编码 + Feature 编码
→ 数据集分片 (Train/Val/Test)
```

**样本格式**：

```python
@dataclass
class TrainingSample:
    features: np.ndarray
    policy_indices: np.ndarray    # 支持 One-Hot 与软标签
    policy_values: np.ndarray
    value: float
    game_id: str
    ply: int
```

**数据集划分（关键）**：**先按完整棋局划分，再生成局面样本**，比例 Train 90% / Val 5% / Test 5%，避免同一盘棋前后局面泄漏。

**清洗规则**：按内容键去重（保留已知结果 > A 层 > game_id）、过滤非法走法、过滤结果不明、保留来源、避免单一来源占比过高（开局/中局/残局分布统计列入后续阶段）。CBL 结果无法从标题/元数据显式语义、将死终局、干净尾窗（含认负/认输行）提取时为 `result="*"`，样本 `value_valid=0`，仅参与 policy。

**数据现状**：`data/chessmanual/` 现有 149 个 CBL + 5 个 PGN（约 1.2 万局）。CBL 存在格式变体，解析器需兼容，以金标准测试集防回归。

**数据质量分层（关键）**：

| 层 | 来源 | 训练用途 |
| --- | --- | --- |
| A 真实对弈 | 专辑、赛事、五羊杯、联网 | policy + value 全量训练，结果标签可信 |
| B 教学/排局 | 专著、古谱、残局、开局、其他 | policy 为主；value 默认不参与 loss（权重 0，可配置上调，建议上限 0.3）——排局胜负是人为设定，不代表局面真实价值 |

按来源配额采样防止单一来源垄断（训练阶段策略）；`manifest.json` 记录来源分布与分层统计。

**数据增强**：180° 旋转 + 红黑互换是严格对称变换，构建期生成镜像样本、无损翻倍。动作字典须配套 `mirror(action_id)` 映射；镜像样本的当前走子方对应原局面的对手，因此 **value 取反**（`value_valid` 不变）；和棋/未知的 0 保持不变。

**存储结构**：

```
datasets/
├── raw/{cbl,pgn}/          # 后续格式/原始数据规划目录；当前管道只写 processed
└── processed/
    ├── {train,validation,test}/shard_XXXXX.npz
    └── manifest.json
```

分片字段（9 项）：`features`(uint8 One-Hot，19 通道，通道 15/16 置 0)、`action_ids`(int32)、`values`(float32)、`value_valid`(uint8)、`tiers`(uint8)、`halfmove`(uint8)、`in_check`(uint8)、`game_ids`(Unicode)、`plies`(int32)。半回合计数与将军信息另存于 `halfmove`/`in_check`，`data/loader.py` 加载时调用 `codec/feature_codec.restore_feature_channels` 重建通道 15/16（阶段 3 已落地）。

---

### 4.7 Training System（训练系统）

**三阶段路线**：

**阶段一：监督学习（必须）**

用人类棋谱训练。配置：

```yaml
training:
  stage: supervised
  epochs: 100
  batch_size: 256
  workers: 1
  optimizer: {name: AdamW, learning_rate: 0.001, weight_decay: 0.0001}
  scheduler: {name: cosine, eta_min: 0.0}
  policy_weight: 1.0
  value_weight: 1.0
  mixed_precision: true
  mixed_precision_dtype: bfloat16
  gradient_clip: 1.0
  log_interval: 50
  validation_interval: 1
  checkpoint_interval: 5
  checkpoint_dir: checkpoints
  log_dir: logs/tensorboard
  run_name: supervised
  best_metric: val_top1
  best_mode: max
```

监控指标：Policy/Value Loss、Top-1/3/5 准确率、Value MAE、Validation Loss。每 epoch 写 latest 与 TensorBoard；`training/epoch_XXXX.pt` 按间隔留档；`best/best.pt` 仅在 `best_metric`（默认 `val_top1`）提升时晋级，旧 best 归档到 `best/archive/`，禁止直接覆盖。训练入口：`python scripts/train_supervised.py`（配置驱动，可覆盖 epochs/device 等；中断后用 `--resume checkpoints/training/epoch_XXXX.pt` 续训）。人类着法准确率≠棋力。

**阶段二：搜索增强训练（推荐）**

```
SL 模型 → Alpha-Beta 搜索 → 生成更强着法
→ 收集搜索结果 → 生成新标签 → 再训练网络
```

本质是专家迭代（Expert Iteration）。避免只用同一模型无限自我强化导致策略偏移。

**阶段三：自对弈强化学习（进阶）**

```
当前模型 → 自对弈（搜索得策略分布，采样/选择动作）
→ 计算终局结果 → 生成训练样本 → Replay Buffer
→ 训练新模型 → 新旧对战 → 更强? 更新: 保留
```

自对弈样本：

```python
@dataclass
class SelfPlaySample:
    features: np.ndarray
    policy_target: np.ndarray
    value_target: float
    game_id: str
    ply: int
    model_version: str
    search_config_version: str
```

Alpha-Beta 路线下 `policy_target` 使用搜索分数软目标或最佳着法硬目标；MCTS 路线下使用访问次数分布。两者明确区分。

自对弈实现入口：`scripts/run_selfplay.py`（生成单期数据集）、`scripts/run_selfplay_iteration.py`（生成 → 候选训练 → 晋级判定闭环）、`scripts/verify_selfplay.py`（自检）；候选训练使用 `scripts/train_supervised.py --stage selfplay --init-checkpoint checkpoints/current/current.pt`，从 current 只加载权重并重置优化器。软目标以 2086 维 `policy_targets` 随 NPZ 分片保存，硬目标只保存 `action_ids`。IDEA 可直接运行 `.run/自对弈闭环.run.xml`（项目 SDK、`PYTHONUNBUFFERED=1`、UTF-8 控制台）。`configs/selfplay.yaml` 的 `log_moves: true` 会按回合输出中文记谱，例如 `第1回合: 红: 炮八平五; 黑: 马2进3`。为打破固定开局的重复对局，`random_opening_plies` 为每局生成合法随机开局，前 `temperature_threshold` 手按根节点分值采样走子；两者只改变实际对局轨迹，不改变搜索增强标签。

**双研究路线共享**：棋盘规则、动作编码、特征编码、网络骨干、棋谱数据、训练数据格式、模型管理、对弈评估。搜索算法可替换而不推翻项目：

- 主路线：ResNet + Alpha-Beta + Expert Iteration
- 研究路线：ResNet + MCTS + AlphaZero 风格自对弈

---

### 4.8 Evaluation（评估与棋力测试）

**三层次**：

**A. 规则测试**：初始合法着法数、特殊走法、将军/将死、长将、重复局面、FEN 往返、Make/Unmake 一致性；固定金标准 CBL 文件 + 期望解析结果做解析回归。

**B. 网络测试**：Top-1/3 准确率、Value MAE、Policy Loss、不同局面类型预测能力。

**C. 对弈测试**：固定对手比赛：
- 随机合法着法 AI
- 手工评估 Alpha-Beta
- SL 纯策略网络
- SL + Alpha-Beta
- 旧版本 ChuxiaoJiang
- Pikafish（强对照组，UCI 引擎，非依赖）

**Elo 计算**：

```
E_A = 1 / (1 + 10^((R_B - R_A)/400))
```

测试要求：红黑互换、相同时间控制、多局、固定开局库、随机先后手、相同硬件。每版本初步对比 ≥100 局，重要升级扩大规模。

实现入口：`scripts/run_arena.py`（搜索 vs 纯策略/随机，默认 100 局）；Elo/区间与晋级判定在 `evaluation/elo.py`、`evaluation/tournament.py`，自检 `scripts/verify_arena.py`。

**模型晋级机制**：

```
candidate → 对战 current → 统计胜率与置信区间
→ 达标? YES: 更新 best_model / NO: 保留旧模型
```

best / latest / training 三类模型分开存储，禁止直接覆盖。晋级判定入口 `scripts/run_promotion.py`（candidate vs current，≥100 局，Wilson 区间下界 >0.5 才晋级；只决策，不覆盖模型）。

---

### 4.9 Protocol（UCCI 协议）

中国象棋传统 GUI 使用 **UCCI**，不是 UCI。原生支持 UCCI，内部独立 Engine API，后续增加 UCI 兼容层。

**接入方式（已定）**：AI 以独立 UCCI 引擎进程运行，象棋 App（C++/ImGui）通过 UCCI 协议通信调用。

```
External GUI → UCCI Adapter → Engine API
                              ├── Game Core
                              ├── Search Engine
                              └── Neural Network
```

**核心命令**：`ucci / isready / setoption / position / go / stop / quit / ponderhit / banmoves / id / ucciok / bestmove`。具体兼容范围以 UCCI 规范与目标 GUI 实测为准。

**实现入口（Python MVP）**：`scripts/run_ucci.py`（或 `python -m chuxiaojiang.cli.engine`）启动标准输入/输出 UCCI 进程；安装包后也可直接调用 `chuxiaojiang-engine`。`protocol/engine.py` 提供与协议解耦的 `ChessEngine` API，`protocol/ucci.py` 负责命令解析和后台搜索线程。已支持 `ucci`、`isready`、`setoption name Hash`、`position startpos/fen`、`go time/movetime/wtime/btime/winc/binc/movestogo/depth/nodes/infinite`、`stop`、`quit`、`banmoves`；每个完成深度输出 `info depth/score/nodes/nps/time/pv`。停止请求按节点检查并立即返回上一完整深度。

ONNX 推理入口：`scripts/export_onnx.py` 导出 checkpoint，`network/onnx_evaluator.py` 通过同一 Evaluator Protocol 接入搜索；Torch/ONNX 后端由 `--backend torch|onnx` 切换。详细命令矩阵与 native 边界见 `docs/05-引擎接口与协议.md`。

**Engine API**：

```python
class ChessEngine:
    def set_position(self, fen, moves): ...
    def search(self, time_limit=None, depth=None, nodes=None): ...
    def stop(self): ...
    def get_best_move(self): ...
```

**时间控制**：同 §4.5。UCCI 层把 `wtime/btime/winc/binc/movestogo` 交给 `search/time_control.py` 生成软/硬时限；迭代加深始终保存上一轮完整搜索结果，超时立即返回已完成最佳着法。

### 4.10 硬件预算（单卡 RTX 3060 6GB）

训练 batch 256 + 混合精度约占 2–3GB 显存；自对弈生成与训练错峰执行，避免显存争抢；搜索推理与训练不并发。数据量增长或网络加宽时，优先减 batch + 梯度累积，而非换卡。

---

## 五、工程目录

```
chuxiaojiang/
├── Readme.md · LICENSE · pyproject.toml · uv.lock
├── configs/{default,model,training,search,selfplay}.yaml
├── assets/action_map/{actions.json,manifest.json}
├── src/chuxiaojiang/
│   ├── core/         # board, piece, move, game_state, move_generator,
│   │                 # rule_validator, repetition, zobrist, fen
│   ├── notation/     # iccs, ucci_notation, chinese_notation
│   ├── codec/        # action_codec, feature_codec
│   ├── data/         # parsers/{cbl,pgn}（xqf/cbr 延后）, game_record,
│   │                 # sample_builder, dataset, loader, validator, exporter
│   ├── network/      # resnet, policy_head, value_head, evaluator, model_registry
│   ├── search/       # search_engine, alphabeta, negamax, pvs, quiescence,
│   │                 # move_ordering, transposition_table, evaluation, time_manager
│   ├── training/     # config, trainer, losses, optimizer, checkpoint, metrics, scheduler
│   ├── selfplay/     # selfplay_runner, game_runner, replay_buffer, sample_collector
│   ├── evaluation/   # arena, elo, tournament, benchmark
│   ├── protocol/     # ucci, uci
│   └── cli/          # train, evaluate, selfplay, convert_data, engine
├── native/           # CMakeLists.txt + C++ core/search/bindings
├── tests/{core,codec,data,network,search}/
├── scripts/          # prepare_dataset, train_supervised, run_selfplay,
│                     # run_selfplay_iteration, run_promotion, verify_*
├── datasets/{raw,processed,selfplay}/
├── checkpoints/{latest,best,training}/
├── logs/
└── docs/{01-环境搭建,02-开发路线图,03-数据规范,04-开发约定,05-引擎接口与协议,06-Pikafish架构借鉴,07-beta模型与GUI接入,08-项目使用说明,09-ONNX部署与C++接入}.md
```

**统一评估接口**位于 `network/evaluator.py`，搜索层只依赖 Protocol，不感知 PyTorch/ONNX 细节。

---

## 六、配置与模型管理

所有实验参数外置 YAML：

```yaml
project: {name: ChuxiaoJiang, version: 0.1.0, seed: 42}
board: {width: 9, height: 10}
action: {encoding: ucci_dictionary, version: 1, size: 2086, dictionary_sha256: ede978506e45e60048af6321edfc23a8ca96b3b79ec8187dc2ed9a80e212dea0}
model:
  architecture: resnet_policy_value
  input_channels: 19
  channels: 128
  residual_blocks: 6
  policy_size: 2086
training:
  stage: supervised
  batch_size: 256
  workers: 1
  epochs: 100
  optimizer: {name: AdamW, learning_rate: 0.001, weight_decay: 0.0001}
  scheduler: {name: cosine, eta_min: 0.0}
  policy_weight: 1.0
  value_weight: 1.0
  mixed_precision: true
  mixed_precision_dtype: bfloat16
  gradient_clip: 1.0
  log_interval: 50
  validation_interval: 1
  checkpoint_interval: 5
  checkpoint_dir: checkpoints
  log_dir: logs/tensorboard
  run_name: supervised
  best_metric: val_top1
  best_mode: max
search:
  algorithm: alphabeta
  max_depth: 12
  time_limit_ms: 3000
  transposition_table_mb: 256
  quiescence: true
  policy_ordering: true
selfplay:
  enabled: false
  games_per_iteration: 100
  replay_buffer_size: 1000000
  temperature_threshold: 12
  random_opening_plies: 4
  max_plies: 120
  time_limit_ms: 50
  max_depth: 8
  transposition_table_mb: 32
  quiescence: true
  quiescence_max_depth: 2
  policy_ordering: true
  target_mode: best_move          # best_move / search_score_soft
  target_temperature_cp: 100.0
  log_moves: true
  validation_fraction: 0.1
  max_samples_per_shard: 50000
evaluation: {enabled: true, games: 100, time_limit_ms: 3000}
```

动作字典已验证 2086 维覆盖全部合法着法（构建与验证脚本见 `scripts/build_action_map.py`、`scripts/verify_action_coverage.py`）。

**Checkpoint 必须包含**：`model_state_dict`、`optimizer_state_dict`、`epoch`、`global_step`、`model_config`、`action_map_hash`、`feature_version`、`dataset_version`、`training_config`、`metrics`、Git Commit、Python/PyTorch/CUDA 版本、随机种子。

---

## 七、分阶段开发路线

| 阶段 | 内容 | 验收标准 |
| --- | --- | --- |
| 一：规则引擎 | 棋盘、FEN、ICCS、合法着法、将军/将死、Make/Unmake、Perft | 可独立完成一盘合法对局 |
| 二：数据管道 | CBL/PGN 解析、GameRecord、回放验证、动作字典、特征编码、数据集生成 | 稳定生成可复现数据集 |
| 三：神经网络 | ResNet 双头、损失、Dataset/DataLoader、Checkpoint | 小样本过拟合成功，全量训练正常 |
| 四：监督学习 | 数据训练、验证评估、Top-K 指标、版本管理 | 稳定着法预测与局面评估 |
| 五：Alpha-Beta | Negamax、Alpha-Beta、PVS、迭代加深、持久 TT、静态搜索、软/硬时间、NN 排序与可选 NN 叶子评估 | 固定时间内稳定搜索，优于纯策略 |
| 六：对弈评估 | 自对弈、Elo、模型对战、Pikafish 对照、回归 | 可量化棋力变化 |
| 七：自对弈 RL | Self-Play、Replay Buffer、搜索增强标签、镜像增强、混合数据训练、晋级、迭代 | 形成持续迭代闭环 |
| 八：工程优化 | C++ 搜索核心、ONNX、UCCI、模型导出、文档 | 可独立部署接入 GUI |

**MVP 范围**：规则引擎、FEN/ICCS、CBL/PGN 解析、动作编码、ResNet 双头、监督学习、Alpha-Beta、NN 评估与排序、置换表、静态搜索、Elo 测试。自对弈 RL、MCTS、C++ 搜索、GPU 批量推理留到后续；ONNX 与 Python UCCI MVP 已完成，`banmoves`、`info` 输出已补齐，native 加速与目标 GUI 联调留到后续。

---

## 八、关键风险与应对

| 风险 | 严重度 | 应对 |
| --- | --- | --- |
| 动作字典不完整 | 高 | 编码前做合法着法覆盖测试；不达标切换 50×90 平面 |
| 规则实现错误 | 极高 | Perft + 独立引擎交叉验证；复杂残局/炮架/蹩腿/将军专项测试 |
| Value 视角不一致 | 极高 | 全部统一当前走子方视角，训练标签同步转换 |
| 棋谱质量差 | 高 | 清洗、过滤、抽样回放验证 |
| 训练数据泄漏 | 高 | 按完整棋局划分数据集 |
| Python 搜索速度不足 | 高 | 迁移 C++ 搜索核心（保持相同动作编码与规则测试集） |
| NN 推理延迟 | 中 | CPU/ONNX/批量推理优化 |
| 自对弈数据质量差 | 高 | 模型对战与数据分布监控 |
| 模型棋力退化 | 高 | 新旧模型晋级机制，不直接覆盖 |
| 重复局面规则缺失 | 高 | 历史局面与长将判定 |
| 第三方库许可证 | 高 | 许可证审查、接口隔离、仅作参考与数据辅助 |
| 训练不可复现 | 中 | 固定配置、数据版本、随机种子、环境快照 |

**三条红线**：
1. 不把人类棋谱预测准确率当作棋力，必须实际对弈测试。
2. 规则引擎不可靠前不开始大规模训练。
3. 监督学习未建立稳定基线前不引入强化学习。

---

## 九、技术基线总结

| 领域 | 选型 |
| --- | --- |
| 开发语言 | Python 3.12 |
| 深度学习 | PyTorch 2.x |
| 数值计算 | NumPy |
| 棋盘 | 一维 90 格数组 |
| 规则引擎 | 自研 Game Core；cchess 仅隔离参考与数据辅助 |
| 棋谱格式 | CBL / PGN（XQF/CBR 延后） |
| 棋盘特征 | 19 通道（当前走子方视角） |
| 动作空间 | 2086 UCCI 字典（已验证覆盖） |
| 网络 | ResNet 双头（Policy + Value） |
| 搜索 | Negamax + Alpha-Beta + PVS + 持久 TT + Quiescence + 软/硬时间（Python） |
| 着法排序 | NN Policy + 传统启发 |
| 评估接口 | `Evaluator` Protocol，可替换 Torch/ONNX |
| 训练 | 监督学习 → 搜索增强 → 自对弈 RL |
| 推理 | PyTorch → ONNX 可选 |
| 高性能搜索 | C++ + pybind11（后续） |
| 外部协议 | UCCI 原生，UCI 兼容层 |
| 棋力评估 | Elo + 对战测试 + Pikafish 对照 |

**训练路线**：

```
人类棋谱(CBL/PGN) → 监督学习(ResNet) → Alpha-Beta 搜索增强
→ 自对弈数据生成 → 强化学习与模型迭代 → 棋力评估与模型晋级
```

**双路线共享底座**：规则、动作编码、特征编码、网络骨干、数据、模型管理、评估。主路线（Alpha-Beta）先落地，研究路线（MCTS）后续并行，搜索算法可替换而不推翻整个项目。

---

## 十、架构冻结检查清单

开发前需确认：

- [x] 棋盘坐标系、FEN、ICCS 统一标准
- [x] 规则引擎接口设计完成
- [x] 重复局面与长将规则策略确定（MVP：三次重复判和、长将方判负）
- [x] 2086 动作字典可行性验证（覆盖全部合法着法）
- [x] 19 通道特征编码规范确定
- [x] Value 统一采用当前走子方视角
- [ ] CBL 清洗与结果标签规则确定
- [ ] 固定测试棋谱与 Perft 基准建立
- [x] 模型配置与训练数据版本规范确定
- [ ] 第三方库许可证与使用边界确认

**建议起始模块**：`core + codec`。这两个模块一旦正确，监督学习、Alpha-Beta、MCTS 和自对弈均可共享，是项目长期演进的地基。