"""按棋局划分训练/验证/测试集，分片写出确定性 NPZ 与可复现 manifest。"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FEATURE_VERSION, FeatureCodec
from chuxiaojiang.data.game_record import GameRecord, tier_of
from chuxiaojiang.data.sample_builder import SampleBatch, build_samples

SPLITS = ("train", "validation", "test")
_AUGMENTATION = "rotate180_swap_color"
_MANIFEST_VERSION = 1
_NPZ_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_NPZ_FIELDS = (
    "features",
    "action_ids",
    "values",
    "value_valid",
    "halfmove",
    "in_check",
    "tiers",
    "game_ids",
    "plies",
)


@dataclass(frozen=True)
class SplitConfig:
    """数据集划分参数；按 game_id 哈希取模 100，阈值由 train/validation/test 比例计算。"""

    train: float = 0.90
    validation: float = 0.05
    test: float = 0.05
    seed: int = 42
    max_samples_per_shard: int = 50000

    def __post_init__(self) -> None:
        if self.train < 0 or self.validation < 0 or self.test < 0:
            raise ValueError("划分比例不得为负数")
        if abs(self.train + self.validation + self.test - 1.0) > 1e-9:
            raise ValueError("train/validation/test 比例之和必须为 1")
        if self.max_samples_per_shard <= 0:
            raise ValueError("max_samples_per_shard 必须为正整数")
        if self.max_samples_per_shard % 2 != 0:
            raise ValueError("max_samples_per_shard 必须为偶数，避免镜像样本对被拆分")


def split_thresholds(config: SplitConfig) -> tuple[int, int]:
    """把比例换算为 0..100 的哈希桶切点：``cut1`` 前为 train，``cut2`` 后为 test。"""
    cut1 = round(config.train * 100)
    cut2 = round((config.train + config.validation) * 100)
    return max(0, min(100, cut1)), max(0, min(100, cut2))


def split_for_game(game_id: str, seed: int, config: SplitConfig | None = None) -> str:
    """按 ``sha256(game_id + seed)`` 前 8 字节取模 100 划分。

    阈值默认 90/95（与冻结契约的 90/5/5 一致）；传入 ``config`` 时按
    ``config.train`` / ``config.validation`` 计算实际切点。
    """
    if config is None:
        cut1, cut2 = 90, 95
    else:
        cut1, cut2 = split_thresholds(config)
    digest = hashlib.sha256(f"{game_id}{seed}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < cut1:
        return "train"
    if bucket < cut2:
        return "validation"
    return "test"


def _content_key(record: GameRecord) -> str:
    """去重内容键：忽略 result，只按初始局面与着法序列计算 SHA-256。"""
    payload = record.initial_fen + "\n" + " ".join(record.moves)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dedupe_rank(record: GameRecord) -> tuple[bool, int, str]:
    """组内保留优先级：结果已知优先、tier A 优先、game_id 字典序最小。"""
    tier_rank = 0 if tier_of(record.source) == "A" else 1
    return (record.result == "*", tier_rank, record.game_id)


def dedupe_records(records: Iterable[GameRecord]) -> tuple[list[GameRecord], dict]:
    """按内容键去重并返回 ``(保留记录, 统计)``；不修改入参。

    同一局面序列即使来自不同来源或带不同 result 也会归入同组，因此去重必须
    发生在按局划分之前，避免同内容不同结果落入不同 split。
    """
    groups: dict[str, list[GameRecord]] = {}
    input_count = 0
    for record in records:
        groups.setdefault(_content_key(record), []).append(record)
        input_count += 1

    kept: list[GameRecord] = []
    duplicate_sources: Counter[str] = Counter()
    duplicate_groups = 0
    for group in groups.values():
        chosen = min(group, key=_dedupe_rank)
        kept.append(chosen)
        if len(group) > 1:
            duplicate_groups += 1
            for record in group:
                if record is not chosen:
                    duplicate_sources[record.source] += 1

    kept.sort(key=lambda item: item.game_id)
    stats = {
        "input_records": input_count,
        "unique_games": len(kept),
        "removed_records": input_count - len(kept),
        "duplicate_groups": duplicate_groups,
        "duplicate_sources": dict(sorted(duplicate_sources.items())),
    }
    return kept, stats


def _default_action_map_path() -> Path:
    return Path(__file__).resolve().parents[3] / "assets" / "action_map" / "actions.json"


def action_map_sha256(path: Path | None = None) -> str:
    """按动作字典构建规范重算 SHA-256（动作串逐行拼接并保留末尾换行）。"""
    actions_path = path or _default_action_map_path()
    payload = json.loads(actions_path.read_text(encoding="utf-8"))
    actions = payload.get("actions")
    if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
        raise ValueError(f"动作字典 actions 字段非法：{actions_path}")
    canonical = "\n".join(actions) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sha256_file(path: Path, extra: Any | None = None) -> str:
    """计算文件 SHA-256；可选把同一字节流同步喂给 split 聚合哈希。"""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
            if extra is not None:
                extra.update(chunk)
    return hasher.hexdigest()


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """写出确定性 NPZ：固定 ZIP 成员时间戳与属性，并流式压缩以控制内存峰值。"""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in _NPZ_FIELDS:
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_NPZ_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # 固定 Unix 来源，避免 Windows/Unix 元数据差异
            info.external_attr = 0o644 << 16
            with archive.open(info, "w") as member:
                np.lib.format.write_array(
                    member, np.ascontiguousarray(arrays[name]), allow_pickle=False
                )


@dataclass
class _SplitWriter:
    """单 split 的顺序分片写出器：缓冲区满 max_samples 即落盘。"""

    split: str
    directory: Path
    max_samples: int
    shards: list[dict] = field(default_factory=list)
    samples_written: int = 0
    _parts: list[tuple[np.ndarray, ...]] = field(default_factory=list, repr=False)
    _game_ids: list[str] = field(default_factory=list, repr=False)
    _count: int = 0
    _aggregate: Any = field(default_factory=hashlib.sha256, repr=False)

    @property
    def sha256(self) -> str:
        """当前 split 全部分片文件字节拼接后的 SHA-256。"""
        return self._aggregate.hexdigest()

    def add(self, batch: SampleBatch) -> None:
        total = len(batch)
        start = 0
        while start < total:
            take = min(self.max_samples - self._count, total - start)
            end = start + take
            self._parts.append(
                (
                    batch.features[start:end],
                    batch.action_ids[start:end],
                    batch.values[start:end],
                    batch.value_valid[start:end],
                    batch.halfmove[start:end],
                    batch.in_check[start:end],
                    batch.tiers[start:end],
                    batch.plies[start:end],
                )
            )
            self._game_ids.extend(batch.game_ids[start:end])
            self._count += take
            start = end
            if self._count == self.max_samples:
                self._flush()

    def _flush(self) -> None:
        if self._count == 0:
            return
        arrays = {
            "features": np.concatenate([part[0] for part in self._parts], axis=0),
            "action_ids": np.concatenate([part[1] for part in self._parts]),
            "values": np.concatenate([part[2] for part in self._parts]),
            "value_valid": np.concatenate([part[3] for part in self._parts]),
            "halfmove": np.concatenate([part[4] for part in self._parts]),
            "in_check": np.concatenate([part[5] for part in self._parts]),
            "tiers": np.concatenate([part[6] for part in self._parts]),
            "game_ids": np.asarray(self._game_ids, dtype=np.str_),
            "plies": np.concatenate([part[7] for part in self._parts]),
        }
        index = len(self.shards)
        filename = f"shard_{index:05d}.npz"
        path = self.directory / filename
        _write_npz(path, arrays)
        digest = _sha256_file(path, self._aggregate)
        self.shards.append(
            {
                "path": f"{self.split}/{filename}",
                "samples": self._count,
                "sha256": digest,
            }
        )
        self.samples_written += self._count
        self._parts.clear()
        self._game_ids.clear()
        self._count = 0

    def finish(self) -> None:
        self._flush()


def _prepare_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        directory = output_dir / split
        directory.mkdir(parents=True, exist_ok=True)
        # 清理旧分片与旧 manifest，避免构建失败时留下与现有分片不一致的清单。
        for stale in sorted(directory.glob("shard_*.npz")):
            stale.unlink()
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()


def build_dataset(
    records: list[GameRecord],
    output_dir: Path,
    *,
    codec: ActionCodec,
    feature_codec: FeatureCodec,
    config: SplitConfig,
    parse_failures: Sequence[tuple[str, str]] | None = None,
    dedupe_stats: dict | None = None,
) -> dict:
    """按 game_id 排序并划分 split，逐局生成样本、分片写盘并返回 manifest 字典。

    调用方应先执行 ``dedupe_records``（按内容去重）再传入本函数；本函数保证
    先按完整棋局分 split 再由 build_samples 展开样本，同一 game_id 不跨 split。
    每局样本按固定顺序追加，分片按 ``max_samples_per_shard`` 顺序切分。
    """
    output_dir = Path(output_dir)
    _prepare_output(output_dir)
    cut1, cut2 = split_thresholds(config)

    writers = {
        split: _SplitWriter(split, output_dir / split, config.max_samples_per_shard)
        for split in SPLITS
    }
    sources: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    games_per_split: Counter[str] = Counter()

    for record in sorted(records, key=lambda item: item.game_id):
        split = split_for_game(record.game_id, config.seed, config)
        batch = build_samples(record, codec, feature_codec)
        writers[split].add(batch)
        sources[record.source] += 1
        tiers[tier_of(record.source)] += 1
        games_per_split[split] += 1

    for writer in writers.values():
        writer.finish()

    failures = sorted((str(path), str(reason)) for path, reason in (parse_failures or ()))
    manifest = {
        "version": _MANIFEST_VERSION,
        "action_map_sha256": action_map_sha256(),
        "feature_version": FEATURE_VERSION,
        "augmentation": _AUGMENTATION,
        "seed": config.seed,
        "split": {
            "train": config.train,
            "validation": config.validation,
            "test": config.test,
        },
        "split_thresholds": {"train_cut": cut1, "validation_cut": cut2},
        "dedupe": dedupe_stats,
        "max_samples_per_shard": config.max_samples_per_shard,
        "record_count": len(records),
        "sample_count": sum(writer.samples_written for writer in writers.values()),
        "splits": {
            split: {
                "games": games_per_split[split],
                "samples": writers[split].samples_written,
                "shards": writers[split].shards,
                "sha256": writers[split].sha256,
            }
            for split in SPLITS
        },
        "sources": dict(sorted(sources.items())),
        "tiers": {"A": tiers["A"], "B": tiers["B"]},
        "parse_failures": [{"path": path, "reason": reason} for path, reason in failures],
    }

    manifest_path = output_dir / "manifest.json"
    text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return manifest
