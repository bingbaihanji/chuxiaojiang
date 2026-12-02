"""合规 checkpoint 的构建、原子保存与严格加载。"""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from chuxiaojiang.codec.feature_codec import FEATURE_VERSION

CHECKPOINT_FIELDS = (
    "model_state_dict",
    "optimizer_state_dict",
    "epoch",
    "global_step",
    "model_config",
    "action_map_hash",
    "feature_version",
    "dataset_version",
    "training_config",
    "metrics",
    "git_commit",
    "python_version",
    "torch_version",
    "cuda_version",
    "seed",
)


def git_commit() -> str:
    """读取当前 Git 提交；不可用时返回 "unknown"（不阻断离线训练）。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def build_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    *,
    epoch: int,
    global_step: int,
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    metrics: Mapping[str, Any],
    action_map_hash: str,
    dataset_version: str,
    seed: int,
) -> dict[str, Any]:
    """组装 checkpoint；环境版本与 Git 提交在保存时冻结。"""
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_config": dict(model_config),
        "action_map_hash": str(action_map_hash),
        "feature_version": int(FEATURE_VERSION),
        "dataset_version": str(dataset_version),
        "training_config": dict(training_config),
        "metrics": dict(metrics),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda or "",
        "seed": int(seed),
    }


def validate_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    """校验 15 个必含字段；缺失或值为 None 均视为不合规。"""
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"checkpoint 必须为映射，实际为 {type(checkpoint).__name__}")
    missing = [key for key in CHECKPOINT_FIELDS if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint 缺少必含字段: {missing}")
    empty = [key for key in CHECKPOINT_FIELDS if checkpoint[key] is None]
    if empty:
        raise ValueError(f"checkpoint 字段不得为 None: {empty}")


def save_checkpoint(path: Path, checkpoint: Mapping[str, Any]) -> None:
    """严格校验后写临时文件并原子替换，避免中断产生半成品。"""
    validate_checkpoint(checkpoint)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(dict(checkpoint), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """读取并校验 checkpoint；使用 ``weights_only=True`` 限制反序列化类型。"""
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=True)
    validate_checkpoint(checkpoint)
    return dict(checkpoint)
