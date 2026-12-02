"""ResNet 双头网络：残差骨干 + Policy/Value 头组合。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from chuxiaojiang.codec.feature_codec import NUM_CHANNELS
from chuxiaojiang.network.policy_head import PolicyHead
from chuxiaojiang.network.value_head import ValueHead

ARCHITECTURE = "resnet_policy_value"


class ResidualBlock(nn.Module):
    """两层 3×3 卷积 + BatchNorm 的残差块。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"残差块通道数必须为正: {channels}")
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ResNetBackbone(nn.Module):
    """输入卷积 stem + 若干残差块。"""

    def __init__(self, in_channels: int, channels: int, blocks: int) -> None:
        super().__init__()
        if in_channels <= 0 or blocks < 0:
            raise ValueError(f"非法骨干参数: in_channels={in_channels}, blocks={blocks}")
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x))


class PolicyValueNet(nn.Module):
    """PolicyValueNet：返回 (policy_logits, value)，value 为当前走子方视角。"""

    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        channels: int = 128,
        blocks: int = 6,
        policy_size: int = 2086,
    ) -> None:
        super().__init__()
        self.backbone = ResNetBackbone(in_channels, channels, blocks)
        self.policy_head = PolicyHead(channels, policy_size)
        self.value_head = ValueHead(channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.policy_head(features), self.value_head(features).squeeze(-1)

    def value_only(self, x: torch.Tensor) -> torch.Tensor:
        """只计算 value，跳过 policy 头；供搜索叶子评估复用骨干。"""
        return self.value_head(self.backbone(x)).squeeze(-1)


def _require_int(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"模型配置 {key} 必须为整数: {value!r}")
    return value


def build_model(model_config: Mapping[str, Any]) -> PolicyValueNet:
    """按 YAML model 段构造网络；只接受冻结的 resnet_policy_value 架构。"""
    if model_config.get("architecture") != ARCHITECTURE:
        raise ValueError(
            f"不支持的模型架构: {model_config.get('architecture')!r}，"
            f"应为 {ARCHITECTURE!r}"
        )
    input_channels = _require_int(model_config, "input_channels")
    if input_channels != NUM_CHANNELS:
        raise ValueError(
            f"input_channels={input_channels} 与特征版本 {NUM_CHANNELS} 通道不一致"
        )
    return PolicyValueNet(
        in_channels=input_channels,
        channels=_require_int(model_config, "channels"),
        blocks=_require_int(model_config, "residual_blocks"),
        policy_size=_require_int(model_config, "policy_size"),
    )
