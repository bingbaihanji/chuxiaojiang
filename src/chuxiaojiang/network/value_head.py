"""Value 头：1×1 卷积 → 90 维 → 256 → tanh 标量。"""

from __future__ import annotations

import torch
from torch import nn

from chuxiaojiang.codec.feature_codec import BOARD_H, BOARD_W


class ValueHead(nn.Module):
    """输出当前走子方视角的胜负预测，取值 [-1, 1]；训练标签同视角。"""

    def __init__(self, channels: int = 128, hidden: int = 256) -> None:
        super().__init__()
        if channels <= 0 or hidden <= 0:
            raise ValueError(f"非法 Value 参数: channels={channels}, hidden={hidden}")
        self.conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(BOARD_H * BOARD_W, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        return torch.tanh(self.fc2(x))
