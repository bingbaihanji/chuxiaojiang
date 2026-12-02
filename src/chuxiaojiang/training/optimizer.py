"""按 YAML 配置构造优化器。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

SUPPORTED = ("adamw",)


def build_optimizer(model: nn.Module, training_config: Mapping[str, Any]) -> Optimizer:
    """构造 AdamW；未知名称/非法超参抛 ValueError。"""
    section = training_config.get("optimizer")
    if not isinstance(section, Mapping):
        raise ValueError("training.optimizer 必须为映射")
    name = str(section.get("name", "")).lower()
    if name not in SUPPORTED:
        raise ValueError(f"不支持的优化器: {name!r}，有效值: {SUPPORTED}")
    learning_rate = float(section["learning_rate"])
    weight_decay = float(section["weight_decay"])
    if learning_rate <= 0.0 or weight_decay < 0.0:
        raise ValueError(f"非法优化器超参: lr={learning_rate}, weight_decay={weight_decay}")
    return torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
