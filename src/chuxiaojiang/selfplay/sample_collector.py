"""自对弈样本收集与确定性分片落盘（兼容训练 DataLoader 的 NPZ 契约）。"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from chuxiaojiang.codec.feature_codec import FEATURE_VERSION
from chuxiaojiang.data.dataset import SplitConfig, action_map_sha256, split_for_game
from chuxiaojiang.selfplay.config import TARGET_MODES
from chuxiaojiang.selfplay.game_runner import SelfPlayGame
from chuxiaojiang.selfplay.replay_buffer import TARGET_DTYPE, ReplayBuffer, SelfPlaySample

_SPLITS = ("train", "validation", "test")
_NPZ_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_BASE_FIELDS = (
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


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """写出字段固定的 NPZ；软目标存在时额外写 policy_targets。"""
    names = list(_BASE_FIELDS)
    if "policy_targets" in arrays:
        names.append("policy_targets")
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
    ) as archive:
        for name in names:
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_NPZ_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            with archive.open(info, "w") as member:
                np.lib.format.write_array(
                    member, np.ascontiguousarray(arrays[name]), allow_pickle=False
                )


def _sha256_file(path: Path, extra: hashlib._Hash | None = None) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
            if extra is not None:
                extra.update(chunk)
    return hasher.hexdigest()


def _arrays(samples: list[SelfPlaySample], target_mode: str) -> dict[str, np.ndarray]:
    expected_target = target_mode == "search_score_soft"
    for sample in samples:
        if (sample.policy_target is not None) != expected_target:
            raise ValueError("selfplay 样本的 policy_target 与 target_mode 不一致")
    arrays = {
        "features": np.stack([sample.features for sample in samples]).astype(
            np.uint8, copy=False
        ),
        "action_ids": np.asarray(
            [sample.action_id for sample in samples], dtype=np.int32
        ),
        "values": np.asarray(
            [sample.value_target for sample in samples], dtype=np.float32
        ),
        "value_valid": np.asarray(
            [sample.value_valid for sample in samples], dtype=np.uint8
        ),
        "halfmove": np.asarray(
            [sample.halfmove for sample in samples], dtype=np.uint8
        ),
        "in_check": np.asarray(
            [sample.in_check for sample in samples], dtype=np.uint8
        ),
        "tiers": np.asarray([sample.tier for sample in samples], dtype=np.uint8),
        "game_ids": np.asarray([sample.game_id for sample in samples], dtype=np.str_),
        "plies": np.asarray([sample.ply for sample in samples], dtype=np.int32),
    }
    if expected_target:
        targets = np.stack(
            [sample.policy_target for sample in samples if sample.policy_target is not None]
        )
        arrays["policy_targets"] = targets.astype(TARGET_DTYPE, copy=False)
    return arrays


class SampleCollector:
    """收集自对弈样本，按对局划分训练/验证并写出自对弈数据集。"""

    def __init__(
        self,
        output_dir: Path,
        *,
        seed: int,
        validation_fraction: float,
        max_samples_per_shard: int,
        max_buffer_samples: int,
        action_map_hash: str,
        target_mode: str,
        model_version: str,
        model_sha256: str,
        search_config_version: str,
        search_config: dict[str, object],
        augmentation: str = "none",
    ) -> None:
        if target_mode not in TARGET_MODES:
            raise ValueError(f"未知 target_mode: {target_mode!r}")
        if augmentation not in ("none", "rotate180_swap_color"):
            raise ValueError(f"未知 augmentation: {augmentation!r}")
        self.output_dir = Path(output_dir)
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(f"自对弈输出目录非空，拒绝覆盖: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.validation_fraction = float(validation_fraction)
        self.max_samples_per_shard = int(max_samples_per_shard)
        if self.max_samples_per_shard <= 0:
            raise ValueError(
                f"max_samples_per_shard 必须为正: {self.max_samples_per_shard}"
            )
        self.action_map_hash = str(action_map_hash)
        self.target_mode = str(target_mode)
        self.model_version = str(model_version)
        self.model_sha256 = str(model_sha256)
        self.search_config_version = str(search_config_version)
        self.search_config = dict(search_config)
        self.augmentation = str(augmentation)
        self.buffer = ReplayBuffer(max_buffer_samples)
        self._split_config = SplitConfig(
            train=1.0 - self.validation_fraction,
            validation=self.validation_fraction,
            test=0.0,
            seed=self.seed,
            max_samples_per_shard=self.max_samples_per_shard,
        )
        self._finished = False

    @property
    def games(self) -> int:
        return self.buffer.game_count

    @property
    def samples(self) -> int:
        return self.buffer.sample_count

    def add_game(self, game: SelfPlayGame, *, split: str | None = None) -> str:
        """追加一局；默认按 game_id 哈希划分。"""
        if self._finished:
            raise RuntimeError("SampleCollector 已 finalize，不能继续追加")
        if split is None:
            # 按着法+结果哈希划分，避免同一盘棋以不同 game_index 泄漏到验证集。
            split = split_for_game(game.content_key, self.seed, self._split_config)
            if split == "test":
                split = "validation"
        if split not in ("train", "validation"):
            raise ValueError(f"自对弈 split 必须为 train/validation: {split!r}")
        self.buffer.add_game(
            game.game_id,
            split,
            game.samples,
            result=game.result,
            moves=game.moves,
        )
        return split

    def finalize(self) -> dict[str, object]:
        """写出全部分片与 manifest；每一局最多被写入一次。"""
        if self._finished:
            raise RuntimeError("SampleCollector 只能 finalize 一次")
        games = list(self.buffer.snapshot())
        if not games:
            raise ValueError("没有可写入的自对弈样本")
        groups: dict[str, list[tuple[str, tuple[SelfPlaySample, ...]]]] = {
            "train": [],
            "validation": [],
            "test": [],
        }
        results: Counter[str] = Counter()
        for game in games:
            groups[game.split].append((game.game_id, game.samples))
            results[game.result] += 1

        # 小数据量时保证训练/验证两侧都有对局；否则 Trainer 无法构造验证集。
        if not groups["validation"] and len(groups["train"]) >= 2:
            moved = groups["train"].pop()
            groups["validation"].append(moved)
        if not groups["train"] and len(groups["validation"]) >= 2:
            moved = groups["validation"].pop()
            groups["train"].append(moved)
        if not groups["train"] or not groups["validation"]:
            raise ValueError("自对弈至少需要 2 局且训练/验证两侧都有样本")

        split_reports: dict[str, dict[str, object]] = {}
        total_samples = 0
        for split in _SPLITS:
            items = groups[split]
            samples = [sample for _, batch in items for sample in batch]
            directory = self.output_dir / split
            directory.mkdir(parents=True, exist_ok=True)
            shards: list[dict[str, object]] = []
            aggregate = hashlib.sha256()
            written = 0
            for index in range(0, len(samples), self.max_samples_per_shard):
                chunk = samples[index : index + self.max_samples_per_shard]
                path = directory / f"shard_{index // self.max_samples_per_shard:05d}.npz"
                _write_npz(path, _arrays(chunk, self.target_mode))
                digest = _sha256_file(path, aggregate)
                shards.append(
                    {
                        "path": f"{split}/{path.name}",
                        "samples": len(chunk),
                        "sha256": digest,
                    }
                )
                written += len(chunk)
            total_samples += written
            split_reports[split] = {
                "games": len(items),
                "samples": written,
                "shards": shards,
                "sha256": aggregate.hexdigest() if written else hashlib.sha256().hexdigest(),
            }

        manifest: dict[str, object] = {
            "version": 1,
            "kind": "selfplay",
            "action_map_sha256": self.action_map_hash,
            "feature_version": FEATURE_VERSION,
            "augmentation": self.augmentation,
            "seed": self.seed,
            "split": {
                "train": 1.0 - self.validation_fraction,
                "validation": self.validation_fraction,
                "test": 0.0,
            },
            "max_samples_per_shard": self.max_samples_per_shard,
            "target_mode": self.target_mode,
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "search_config_version": self.search_config_version,
            "search_config": self.search_config,
            "record_count": len(games),
            "sample_count": total_samples,
            "splits": split_reports,
            "sources": {"selfplay": len(games)},
            "tiers": {"A": total_samples, "B": 0},
            "results": dict(sorted(results.items())),
        }
        manifest_path = self.output_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._finished = True
        self.buffer.clear()
        return manifest


def default_action_map_hash() -> str:
    """入口脚本使用的动作字典指纹。"""
    return action_map_sha256()
