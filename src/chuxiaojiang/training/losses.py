"""监督学习损失：policy 交叉熵 + 按分层加权的 value MSE。"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor
from torch.nn import functional


@dataclass(frozen=True)
class LossWeights:
    """损失权重；tier_value_weights 下标为 tier id（0=A，1=B）。"""

    policy: float = 1.0
    value: float = 1.0
    tier_value_weights: tuple[float, float] = (1.0, 0.0)

    def __post_init__(self) -> None:
        values = (self.policy, self.value, *self.tier_value_weights)
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in values):
            raise ValueError(f"损失权重必须为数值: {values!r}")
        if any(float(item) < 0.0 for item in values):
            raise ValueError(f"损失权重不得为负: {values!r}")
        if len(self.tier_value_weights) != 2:
            raise ValueError("tier_value_weights 必须为 (A, B) 两个值")


@dataclass(frozen=True)
class LossResult:
    """总损失与分项；分项用于记录指标，调用方负责 detach。"""

    total: Tensor
    policy: Tensor
    value: Tensor


def compute_loss(
    policy_logits: Tensor,
    values: Tensor,
    action_ids: Tensor,
    value_targets: Tensor,
    value_valid: Tensor,
    tiers: Tensor,
    weights: LossWeights,
) -> LossResult:
    """计算监督损失。

    Args:
        policy_logits: (B, 2086) logits。
        values: (B,) 网络预测，当前走子方视角。
        action_ids: (B,) 人类着法动作 ID。
        value_targets: (B,) 当前走子方视角标签（+1/0/-1）。
        value_valid: (B,) 0/1，结果未知样本不参与 value loss。
        tiers: (B,) 0=A / 1=B。
        weights: 损失权重与分层 value 权重。

    Raises:
        ValueError: 批量维度不一致、tier 越界或输入为空。
    """
    batch = policy_logits.shape[0]
    if policy_logits.ndim != 2:
        raise ValueError(f"policy_logits 维度应为 2: {tuple(policy_logits.shape)}")
    for name, tensor in (
        ("values", values),
        ("action_ids", action_ids),
        ("value_targets", value_targets),
        ("value_valid", value_valid),
        ("tiers", tiers),
    ):
        if tensor.shape != (batch,):
            raise ValueError(f"{name} 形状应为 ({batch},): {tuple(tensor.shape)}")
    if batch == 0:
        raise ValueError("损失计算不支持空批次")
    tier_weights = policy_logits.new_tensor(weights.tier_value_weights)
    tier_index = tiers.long()
    if bool((tier_index < 0).any()) or bool((tier_index >= len(weights.tier_value_weights)).any()):
        raise ValueError("tiers 含越界值，有效范围 0..1")

    policy_loss = functional.cross_entropy(policy_logits, action_ids.long())
    per_sample = (values - value_targets).pow(2)
    sample_weight = value_valid.to(dtype=values.dtype) * tier_weights[tier_index]
    denominator = sample_weight.sum()
    if float(denominator) > 0.0:
        value_loss = (per_sample * sample_weight).sum() / denominator
    else:
        value_loss = policy_logits.new_zeros(())
    total = weights.policy * policy_loss + weights.value * value_loss
    return LossResult(total=total, policy=policy_loss, value=value_loss)
