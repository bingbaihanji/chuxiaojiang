"""按 YAML 配置构造学习率调度器。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    SequentialLR,
)

SUPPORTED = ("cosine",)


def build_scheduler(
    optimizer: Optimizer,
    training_config: Mapping[str, Any],
    epochs: int,
) -> LRScheduler:
    """构造 cosine 调度器；可选 warmup_epochs 线性预热。"""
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
    warmup_epochs = int(section.get("warmup_epochs", 0))
    if warmup_epochs < 0:
        raise ValueError(f"warmup_epochs 不得为负: {warmup_epochs}")
    # 短训练自动收缩 warmup，避免 --epochs 1 时无法构造调度器。
    warmup_epochs = min(warmup_epochs, max(0, epochs - 1))
    if warmup_epochs == 0:
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    start_factor = float(section.get("warmup_start_factor", 0.1))
    if not 0.0 < start_factor <= 1.0:
        raise ValueError(f"warmup_start_factor 必须在 (0,1] 内: {start_factor}")
    warmup = LinearLR(
        optimizer,
        start_factor=start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - warmup_epochs),
        eta_min=eta_min,
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
