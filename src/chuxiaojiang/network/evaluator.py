"""统一评估接口：搜索层只依赖本 Protocol，不感知 PyTorch / ONNX 细节。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    import torch
from numpy.typing import NDArray


class Evaluator(Protocol):
    """局面评估器接口。

    实现方可替换为 TorchEvaluator / ONNXEvaluator / HandCraftedEvaluator /
    RandomEvaluator / MockEvaluator。视角约定见 docs/04-开发约定.md。
    特征与 policy 期望 float32，实现方保证。
    """

    def evaluate(
        self,
        features: NDArray[np.float32],
        legal_actions: list[int],
    ) -> tuple[NDArray[np.float32], float]:
        """评估当前局面。

        Args:
            features: 形状 (C, 10, 9) 的局面特征张量（FeatureCodec 输出）。
            legal_actions: 合法动作 ID 列表（ActionCodec 编码）。

        Returns:
            (policy, value)：
            policy 为与 legal_actions 等长的归一化概率分布——
            len(policy) == len(legal_actions)，policy[i] 对应 legal_actions[i]，
            各元素非负、总和为 1；排序分语义的实现方须自行归一化。
            value 为当前走子方视角的胜负预测，取值 [-1, 1]。
        """
        ...

    def evaluate_value(self, features: NDArray[np.float32]) -> float:
        """只返回当前走子方视角 value，不计算 legal_actions 上的 policy。

        搜索叶子评估只需 value；实现方可以走比 :meth:`evaluate` 更短的前向，
        但仍须返回 [-1, 1] 且与 :meth:`evaluate` 的 value 语义一致。
        """
        ...


class TorchEvaluator:
    """PyTorch PolicyValueNet 评估器；按最后一行合法动作做 softmax。"""

    def __init__(
        self,
        checkpoint_path: Path,
        device: str | torch.device = "cpu",
    ) -> None:
        # 延迟导入 torch/training，保持本模块顶层只暴露 Protocol 依赖。
        import torch

        from chuxiaojiang.codec.feature_codec import (
            BOARD_H,
            BOARD_W,
            FEATURE_VERSION,
            NUM_CHANNELS,
        )
        from chuxiaojiang.network.resnet import build_model
        from chuxiaojiang.training.checkpoint import load_checkpoint

        checkpoint = load_checkpoint(checkpoint_path)
        if int(checkpoint["feature_version"]) != FEATURE_VERSION:
            raise ValueError(
                f"checkpoint feature_version={checkpoint['feature_version']}，"
                f"当前特征版本 {FEATURE_VERSION}"
            )
        self._torch = torch
        self._channels = NUM_CHANNELS
        self._board_h = BOARD_H
        self._board_w = BOARD_W
        self.device = torch.device(device)
        self.model = build_model(checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.feature_version = FEATURE_VERSION
        self.action_map_hash = str(checkpoint["action_map_hash"])

    def evaluate(
        self,
        features: NDArray[np.float32],
        legal_actions: list[int],
    ) -> tuple[NDArray[np.float32], float]:
        """返回合法动作概率分布与当前走子方 value。"""
        array = np.asarray(features, dtype=np.float32)
        expected = (self._channels, self._board_h, self._board_w)
        if array.shape != expected:
            raise ValueError(f"特征形状应为 {expected}，实际为 {array.shape}")
        if not legal_actions:
            raise ValueError("legal_actions 不能为空")
        torch = self._torch
        inputs = torch.as_tensor(array, dtype=torch.float32, device=self.device).unsqueeze(0)
        actions = torch.as_tensor(legal_actions, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits, value = self.model(inputs)
            legal_logits = logits[0].index_select(0, actions)
            policy = torch.softmax(legal_logits, dim=0)
        return policy.cpu().numpy().astype(np.float32), float(value.item())

    def evaluate_value(self, features: NDArray[np.float32]) -> float:
        """只走 backbone + value 头，跳过 policy 头以降低搜索叶子开销。"""
        array = np.asarray(features, dtype=np.float32)
        expected = (self._channels, self._board_h, self._board_w)
        if array.shape != expected:
            raise ValueError(f"特征形状应为 {expected}，实际为 {array.shape}")
        torch = self._torch
        inputs = torch.as_tensor(array, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            value = self.model.value_only(inputs)
        return float(value.item())
