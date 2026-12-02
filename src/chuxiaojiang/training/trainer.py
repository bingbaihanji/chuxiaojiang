"""监督学习训练循环：训练/验证、AMP、TensorBoard 与模型版本管理。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from loguru import logger
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from chuxiaojiang.network.model_registry import ModelRegistry
from chuxiaojiang.training.checkpoint import build_checkpoint
from chuxiaojiang.training.losses import LossWeights, compute_loss
from chuxiaojiang.training.metrics import MetricsAccumulator


@dataclass(frozen=True)
class EpochResult:
    """单个 epoch 的训练/验证结果。"""

    epoch: int
    global_step: int
    train: dict[str, float]
    validation: dict[str, float]


class Trainer:
    """配置驱动的监督学习训练器。"""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        train_loader: DataLoader,
        val_loader: DataLoader,
        *,
        loss_weights: LossWeights,
        model_config: Mapping[str, Any],
        training_config: Mapping[str, Any],
        registry: ModelRegistry,
        action_map_hash: str,
        dataset_version: str,
        seed: int,
        device: torch.device,
        writer: SummaryWriter | None = None,
        global_step: int = 0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_weights = loss_weights
        self.model_config = dict(model_config)
        self.training_config = dict(training_config)
        section = self.training_config.get("training", self.training_config)
        if not isinstance(section, Mapping):
            raise ValueError("training_config['training'] 必须为映射")
        self.training = dict(section)
        self.registry = registry
        self.action_map_hash = str(action_map_hash)
        self.dataset_version = str(dataset_version)
        self.seed = int(seed)
        self.device = device
        self.writer = writer
        self.global_step = int(global_step)

        self.policy_weight = float(self.training["policy_weight"])
        self.value_weight = float(self.training["value_weight"])
        self.gradient_clip = float(self.training["gradient_clip"])
        self.log_interval = int(self.training["log_interval"])
        self.validation_interval = int(self.training["validation_interval"])
        self.checkpoint_interval = int(self.training["checkpoint_interval"])
        for name, value in (
            ("log_interval", self.log_interval),
            ("validation_interval", self.validation_interval),
            ("checkpoint_interval", self.checkpoint_interval),
        ):
            if value <= 0:
                raise ValueError(f"{name} 必须为正: {value}")

        self.use_amp = device.type == "cuda" and bool(
            self.training["mixed_precision"]
        )
        dtype_name = str(self.training["mixed_precision_dtype"]).lower()
        dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16}
        if dtype_name not in dtypes:
            raise ValueError(f"不支持的 mixed_precision_dtype: {dtype_name!r}")
        self.amp_dtype = dtypes[dtype_name]
        # bfloat16 与 float32 同指数范围，无需梯度缩放；仅 float16 启用 scaler。
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16
        )

    def fit(
        self,
        epochs: int,
        *,
        start_epoch: int = 0,
        max_batches: int | None = None,
        val_max_batches: int | None = None,
    ) -> list[EpochResult]:
        """训练至 epochs；max_batches/val_max_batches 仅用于快速验证。"""
        if epochs <= start_epoch:
            raise ValueError(f"epochs={epochs} 必须大于 start_epoch={start_epoch}")
        if max_batches is not None and max_batches <= 0:
            raise ValueError(f"max_batches 必须为正: {max_batches}")
        if val_max_batches is not None and val_max_batches <= 0:
            raise ValueError(f"val_max_batches 必须为正: {val_max_batches}")

        history: list[EpochResult] = []
        for epoch in range(start_epoch, epochs):
            self.train_loader.dataset.set_epoch(epoch)
            train_metrics = self._train_epoch(epoch, max_batches)
            validation: dict[str, float] = {}
            if (epoch + 1) % self.validation_interval == 0:
                validation = self._validate(val_max_batches)
            self.scheduler.step()

            checkpoint = self._build_checkpoint(epoch, train_metrics, validation)
            self.registry.save_latest(checkpoint)
            if (epoch + 1) % self.checkpoint_interval == 0 or epoch + 1 == epochs:
                self.registry.save_training(checkpoint, epoch + 1)
            if validation and self.registry.save_best(checkpoint, validation):
                logger.info("epoch {} 刷新 best 指标", epoch + 1)

            self._write_metrics(epoch, train_metrics, validation)
            result = EpochResult(
                epoch=epoch + 1,
                global_step=self.global_step,
                train=train_metrics,
                validation=validation,
            )
            history.append(result)
            logger.info(
                "epoch {}/{} train_top1={:.4f} val_top1={:.4f} val_value_mae={:.4f}",
                epoch + 1,
                epochs,
                train_metrics.get("train_top1", 0.0),
                validation.get("val_top1", 0.0),
                validation.get("val_value_mae", 0.0),
            )
        if self.writer is not None:
            self.writer.flush()
        return history

    def _train_epoch(
        self,
        epoch: int,
        max_batches: int | None,
    ) -> dict[str, float]:
        self.model.train()
        accumulator = MetricsAccumulator()
        running_loss = 0.0
        logged_steps = 0
        for step, batch in enumerate(self.train_loader):
            if max_batches is not None and step >= max_batches:
                break
            features, action_ids, values, valid, tiers, policy_target = (
                self._move_batch(batch)
            )
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=self.amp_dtype, enabled=self.use_amp
            ):
                policy_logits, value_pred = self.model(features)
                loss = compute_loss(
                    policy_logits,
                    value_pred,
                    action_ids,
                    values,
                    valid,
                    tiers,
                    self.loss_weights,
                    policy_targets=policy_target,
                )
            if not torch.isfinite(loss.total):
                raise RuntimeError(f"epoch {epoch} step {step} 出现非有限损失")
            self.scaler.scale(loss.total).backward()
            if self.gradient_clip > 0.0:
                if self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.global_step += 1

            accumulator.update(
                policy_logits.detach(),
                value_pred.detach(),
                action_ids,
                values,
                valid,
                tiers,
                loss.policy,
                self.loss_weights,
            )
            running_loss += float(loss.total.detach())
            logged_steps += 1
            if logged_steps >= self.log_interval:
                logger.info(
                    "epoch {} step {} loss={:.4f}",
                    epoch + 1,
                    self.global_step,
                    running_loss / logged_steps,
                )
                running_loss = 0.0
                logged_steps = 0
        return accumulator.as_dict(
            prefix="train_",
            policy_weight=self.policy_weight,
            value_weight=self.value_weight,
        )

    def _validate(self, max_batches: int | None) -> dict[str, float]:
        self.model.eval()
        accumulator = MetricsAccumulator()
        with torch.no_grad():
            for step, batch in enumerate(self.val_loader):
                if max_batches is not None and step >= max_batches:
                    break
                features, action_ids, values, valid, tiers, policy_target = (
                    self._move_batch(batch)
                )
                with torch.amp.autocast(
                    "cuda", dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    policy_logits, value_pred = self.model(features)
                    loss = compute_loss(
                        policy_logits,
                        value_pred,
                        action_ids,
                        values,
                        valid,
                        tiers,
                        self.loss_weights,
                        policy_targets=policy_target,
                    )
                accumulator.update(
                    policy_logits,
                    value_pred,
                    action_ids,
                    values,
                    valid,
                    tiers,
                    loss.policy,
                    self.loss_weights,
                )
        return accumulator.as_dict(
            prefix="val_",
            policy_weight=self.policy_weight,
            value_weight=self.value_weight,
        )

    def _move_batch(
        self, batch: Mapping[str, torch.Tensor]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        features = batch["features"].to(self.device, non_blocking=True)
        action_ids = batch["action_id"].to(self.device, non_blocking=True)
        values = batch["value"].to(self.device, non_blocking=True)
        valid = batch["value_valid"].to(self.device, non_blocking=True)
        tiers = batch["tier"].to(self.device, non_blocking=True)
        policy_target = batch.get("policy_target")
        if policy_target is not None:
            policy_target = policy_target.to(
                self.device, dtype=torch.float32, non_blocking=True
            )
        return features, action_ids, values, valid, tiers, policy_target

    def _build_checkpoint(
        self,
        epoch: int,
        train_metrics: Mapping[str, float],
        validation: Mapping[str, float],
    ) -> dict[str, Any]:
        checkpoint = build_checkpoint(
            self.model,
            self.optimizer,
            epoch=epoch + 1,
            global_step=self.global_step,
            model_config=self.model_config,
            training_config=self.training_config,
            metrics={
                "epoch": epoch + 1,
                "global_step": self.global_step,
                "train": dict(train_metrics),
                "validation": dict(validation),
            },
            action_map_hash=self.action_map_hash,
            dataset_version=self.dataset_version,
            seed=self.seed,
        )
        checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        return checkpoint

    def _write_metrics(
        self,
        epoch: int,
        train_metrics: Mapping[str, float],
        validation: Mapping[str, float],
    ) -> None:
        if self.writer is None:
            return
        for key, value in train_metrics.items():
            self.writer.add_scalar(f"train/{key}", value, epoch + 1)
        for key, value in validation.items():
            self.writer.add_scalar(f"val/{key}", value, epoch + 1)
        self.writer.add_scalar(
            "lr", float(self.optimizer.param_groups[0]["lr"]), epoch + 1
        )
