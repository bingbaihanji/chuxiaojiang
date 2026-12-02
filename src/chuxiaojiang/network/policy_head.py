"""Policy 头：1×1 卷积 → 展平 → 动作 logits。"""

from __future__ import annotations

import torch
from torch import nn

from chuxiaojiang.codec.feature_codec import BOARD_H, BOARD_W


class PolicyHead(nn.Module):
    """输出动作字典 logits；非法动作掩码由调用方在 softmax 前施加。"""

    def __init__(self, channels: int = 128, policy_size: int = 2086) -> None:
        super().__init__()
        if channels <= 0 or policy_size <= 0:
            raise ValueError(f"非法 Policy 参数: channels={channels}, policy_size={policy_size}")
        self.conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(2 * BOARD_H * BOARD_W, policy_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = torch.flatten(x, 1)
        return self.fc(x)
