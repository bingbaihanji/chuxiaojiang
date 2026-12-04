"""训练/验证指标累计：Top-K、Value MAE 与损失。"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor

from chuxiaojiang.training.losses import LossWeights

_TOP_K = (1, 3, 5)
_CALIBRATION_BINS = 10


@dataclass
class MetricsAccumulator:
    """跨 batch 累计指标；每个 epoch/验证集新建一个实例。"""

    samples: int = 0
    policy_loss_sum: float = 0.0
    top1_correct: int = 0
    top3_correct: int = 0
    top5_correct: int = 0
    value_abs_sum: float = 0.0
    value_count: int = 0
    value_abs_a_sum: float = 0.0
    value_count_a: int = 0
    value_abs_b_sum: float = 0.0
    value_count_b: int = 0
    value_sq_weighted_sum: float = 0.0
    value_weight_sum: float = 0.0
    value_brier_sum: float = 0.0
    value_brier_count: int = 0
    calibration_prediction_sum: list[float] = field(
        default_factory=lambda: [0.0] * _CALIBRATION_BINS
    )
    calibration_target_sum: list[float] = field(
        default_factory=lambda: [0.0] * _CALIBRATION_BINS
    )
    calibration_count: list[int] = field(
        default_factory=lambda: [0] * _CALIBRATION_BINS
    )

    def update(
        self,
        policy_logits: Tensor,
        values: Tensor,
        action_ids: Tensor,
        value_targets: Tensor,
        value_valid: Tensor,
        tiers: Tensor,
        policy_loss: Tensor,
        weights: LossWeights,
    ) -> None:
        """累计一个 batch。

        Raises:
            ValueError: 批量维度为空或 logits 非二维。
        """
        if policy_logits.ndim != 2:
            raise ValueError(f"policy_logits 维度应为 2: {tuple(policy_logits.shape)}")
        batch = int(policy_logits.shape[0])
        if batch == 0:
            raise ValueError("指标累计不支持空批次")
        self.samples += batch
        self.policy_loss_sum += float(policy_loss.detach()) * batch

        k = min(max(_TOP_K), int(policy_logits.shape[1]))
        top = policy_logits.topk(k, dim=1).indices
        matches = top == action_ids.view(-1, 1)
        self.top1_correct += int(matches[:, :1].sum())
        self.top3_correct += int(matches[:, :3].sum())
        self.top5_correct += int(matches[:, :5].sum())

        errors = (values - value_targets).abs()
        valid = value_valid.bool()
        if bool(valid.any()):
            self.value_abs_sum += float(errors[valid].sum())
            self.value_count += int(valid.sum())
            probabilities = ((values[valid] + 1.0) * 0.5).clamp(0.0, 1.0)
            targets = ((value_targets[valid] + 1.0) * 0.5).clamp(0.0, 1.0)
            self.value_brier_sum += float((probabilities - targets).square().sum())
            self.value_brier_count += int(valid.sum())
            bins = (probabilities * _CALIBRATION_BINS).long().clamp(
                max=_CALIBRATION_BINS - 1
            )
            for bucket in range(_CALIBRATION_BINS):
                selected = bins == bucket
                if bool(selected.any()):
                    self.calibration_prediction_sum[bucket] += float(
                        probabilities[selected].sum()
                    )
                    self.calibration_target_sum[bucket] += float(targets[selected].sum())
                    self.calibration_count[bucket] += int(selected.sum())
        valid_a = valid & (tiers == 0)
        if bool(valid_a.any()):
            self.value_abs_a_sum += float(errors[valid_a].sum())
            self.value_count_a += int(valid_a.sum())
        valid_b = valid & (tiers == 1)
        if bool(valid_b.any()):
            self.value_abs_b_sum += float(errors[valid_b].sum())
            self.value_count_b += int(valid_b.sum())

        tier_weights = values.new_tensor(weights.tier_value_weights)
        sample_weight = value_valid.to(values.dtype) * tier_weights[tiers.long()]
        self.value_sq_weighted_sum += float(((values - value_targets) ** 2 * sample_weight).sum())
        self.value_weight_sum += float(sample_weight.sum())

    def as_dict(
        self,
        *,
        prefix: str = "",
        policy_weight: float = 1.0,
        value_weight: float = 1.0,
    ) -> dict[str, float]:
        """返回汇总指标；样本为 0 时返回空字典。"""
        if self.samples == 0:
            return {}
        policy_loss = self.policy_loss_sum / self.samples
        value_loss = (
            self.value_sq_weighted_sum / self.value_weight_sum
            if self.value_weight_sum > 0.0
            else 0.0
        )
        calibration_error = 0.0
        if self.value_brier_count:
            for predicted, target, count in zip(
                self.calibration_prediction_sum,
                self.calibration_target_sum,
                self.calibration_count,
                strict=True,
            ):
                if count:
                    calibration_error += abs(predicted / count - target / count) * count
            calibration_error /= self.value_brier_count

        metrics = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "loss": policy_weight * policy_loss + value_weight * value_loss,
            "top1": self.top1_correct / self.samples,
            "top3": self.top3_correct / self.samples,
            "top5": self.top5_correct / self.samples,
            "value_mae": self.value_abs_sum / self.value_count if self.value_count else 0.0,
            "value_mae_a": self.value_abs_a_sum / self.value_count_a
            if self.value_count_a
            else 0.0,
            "value_mae_b": self.value_abs_b_sum / self.value_count_b
            if self.value_count_b
            else 0.0,
            "value_brier": self.value_brier_sum / self.value_brier_count
            if self.value_brier_count
            else 0.0,
            "value_ece": calibration_error,
            "samples": float(self.samples),
        }
        return {f"{prefix}{key}": value for key, value in metrics.items()}
