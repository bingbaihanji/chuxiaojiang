"""按 YAML 配置构造学习率调度器。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler

SUPPORTED = ("cosine",)


def build_scheduler(
    optimizer: Optimizer,
    training_config: Mapping[str, Any],
    epochs: int,
) -> LRScheduler:
    """构造 cosine 调度器；T_max=epochs。"""
    if epochs <= 0:
        raise ValueError(f"epochs 必须为正: {epochs}")
    section = training_config.get("scheduler")
    if not isinstance(section, Mapping):
        raise ValueError("training.scheduler 必须为映射")
    name = str(section.get("name", "")).lower()
    if name not in SUPPORTED:
        raise ValueError(f"不支持的调度器: {name!r}，有效值: {SUPPORTED}")
    eta_min = float(section.get("eta_min", 0.0))
    if eta_min < 0.0:
        raise ValueError(f"eta_min 不得为负: {eta_min}")
    return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
