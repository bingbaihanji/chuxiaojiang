"""NPZ 分片流式数据集、通道重建与 DataLoader 构建。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from chuxiaojiang.codec.feature_codec import restore_feature_channels

SPLITS = ("train", "validation", "test")


def list_shards(processed_dir: Path, split: str) -> list[Path]:
    """返回某 split 的排序后分片路径；无分片视为错误。"""
    if split not in SPLITS:
        raise ValueError(f"未知 split: {split!r}，有效值: {SPLITS}")
    directory = Path(processed_dir) / split
    shards = sorted(directory.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"{directory} 下没有 shard_*.npz 分片")
    return shards


def dataset_version(processed_dir: Path) -> str:
    """数据集版本：manifest 的 version + manifest 文件 SHA-256。"""
    manifest_path = Path(processed_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"数据集清单不存在: {manifest_path}")
    raw = manifest_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict) or "version" not in payload:
        raise ValueError(f"数据集清单缺少 version 字段: {manifest_path}")
    digest = hashlib.sha256(raw).hexdigest()
    return f"v{payload['version']}-{digest}"


def combined_dataset_version(processed_dirs: Sequence[Path]) -> str:
    """多数据集混合训练版本；按传入顺序聚合各 manifest 版本。"""
    directories = [Path(path) for path in processed_dirs]
    if not directories:
        raise ValueError("数据集目录不能为空")
    if len(directories) == 1:
        return dataset_version(directories[0])
    versions = [dataset_version(directory) for directory in directories]
    digest = hashlib.sha256("\n".join(versions).encode("utf-8")).hexdigest()
    return f"multi-{digest}"


class ShardIterableDataset(IterableDataset[dict[str, torch.Tensor]]):
    """逐分片流式读取；每个 worker 负责分片子集，单次内存约一个分片。

    ``set_epoch`` 改变洗牌顺序；每个 epoch 迭代前必须调用一次。
    shuffle=True 时先按 worker/epoch 洗牌分片，再洗牌分片内样本。
    """

    def __init__(
        self,
        shards: Sequence[Path],
        *,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not shards:
            raise ValueError("分片列表不能为空")
        self._shards = [Path(path) for path in shards]
        for path in self._shards:
            if not path.is_file():
                raise FileNotFoundError(f"分片不存在: {path}")
        self._shuffle = shuffle
        self._seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """设置当前 epoch；洗牌顺序由 (seed, epoch, worker_id) 确定。"""
        if epoch < 0:
            raise ValueError(f"epoch 不得为负: {epoch}")
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        shards = list(self._shards[worker_id::num_workers])
        rng = np.random.default_rng([self._seed, self._epoch, worker_id])
        if self._shuffle and len(shards) > 1:
            shards = [shards[index] for index in rng.permutation(len(shards))]

        for path in shards:
            with np.load(path, allow_pickle=False) as data:
                features = data["features"]
                action_ids = data["action_ids"]
                values = data["values"]
                value_valid = data["value_valid"]
                tiers = data["tiers"]
                halfmove = data["halfmove"]
                in_check = data["in_check"]
                policy_targets = (
                    data["policy_targets"]
                    if "policy_targets" in data.files
                    else None
                )
                count = int(features.shape[0])
                order = rng.permutation(count) if self._shuffle else np.arange(count)
                for index in order:
                    rebuilt = restore_feature_channels(
                        features[index], halfmove[index], in_check[index]
                    )
                    sample = {
                        "features": torch.from_numpy(rebuilt),
                        "action_id": torch.tensor(int(action_ids[index]), dtype=torch.long),
                        "value": torch.tensor(float(values[index]), dtype=torch.float32),
                        "value_valid": torch.tensor(int(value_valid[index]), dtype=torch.long),
                        "tier": torch.tensor(int(tiers[index]), dtype=torch.long),
                    }
                    if policy_targets is not None:
                        sample["policy_target"] = torch.from_numpy(
                            policy_targets[index]
                        ).float()
                    yield sample


def collate_samples(samples: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """把硬目标与软目标样本统一成一个 batch。

    单数据集内部目标类型一致，默认 collate 即可；混合监督数据（硬目标）与
    自对弈数据（软目标）时，同一 batch 可能同时出现两种样本。这里把缺失
    ``policy_target`` 的硬目标样本展开为 one-hot，保证训练损失始终能收到
    一个完整的 2086 维目标矩阵。
    """
    if not samples:
        raise ValueError("不能收集空 batch")
    batch = {
        "features": torch.stack([sample["features"] for sample in samples]),
        "action_id": torch.stack([sample["action_id"] for sample in samples]),
        "value": torch.stack([sample["value"] for sample in samples]),
        "value_valid": torch.stack([sample["value_valid"] for sample in samples]),
        "tier": torch.stack([sample["tier"] for sample in samples]),
    }
    soft_targets = [
        sample["policy_target"] for sample in samples if "policy_target" in sample
    ]
    if soft_targets:
        policy_size = int(soft_targets[0].numel())
        for target in soft_targets:
            if target.numel() != policy_size:
                raise ValueError("同一 batch 的软目标维度不一致")
        target_matrix = torch.zeros(
            (len(samples), policy_size), dtype=torch.float32
        )
        for index, sample in enumerate(samples):
            if "policy_target" in sample:
                target_matrix[index] = sample["policy_target"]
            else:
                action = int(sample["action_id"])
                if not 0 <= action < policy_size:
                    raise ValueError(f"硬目标 action_id 越界: {action}")
                target_matrix[index, action] = 1.0
        batch["policy_target"] = target_matrix
    return batch


def build_dataloader(
    shards: Sequence[Path],
    *,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = True,
    seed: int = 42,
    pin_memory: bool | None = None,
    drop_last: bool = False,
) -> DataLoader:
    """构建训练/验证 DataLoader；epoch 切换前调用 ``loader.dataset.set_epoch(epoch)``。"""
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正: {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers 不得为负: {num_workers}")
    dataset = ShardIterableDataset(shards, shuffle=shuffle, seed=seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_samples,
    )
