"""验证阶段 4 训练产物、checkpoint 字段与 best/latest/training 版本目录。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from chuxiaojiang.data.loader import dataset_version
from chuxiaojiang.network import build_model
from chuxiaojiang.training.checkpoint import CHECKPOINT_FIELDS, load_checkpoint
from chuxiaojiang.training.config import load_config
from chuxiaojiang.training.optimizer import build_optimizer
from chuxiaojiang.training.scheduler import build_scheduler

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
REQUIRED_TRAINING_KEYS = (
    "optimizer",
    "scheduler",
    "log_interval",
    "validation_interval",
    "checkpoint_interval",
    "checkpoint_dir",
    "log_dir",
    "run_name",
    "best_metric",
    "best_mode",
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _check_config(config: dict) -> None:
    training = config["training"]
    missing = [key for key in REQUIRED_TRAINING_KEYS if key not in training]
    if missing:
        raise AssertionError(f"训练配置缺少字段: {missing}")
    model = build_model(config["model"])
    optimizer = build_optimizer(model, training)
    scheduler = build_scheduler(optimizer, training, int(training["epochs"]))
    warmup = int(training["scheduler"].get("warmup_epochs", 0))
    if warmup:
        from torch.optim.lr_scheduler import SequentialLR

        assert isinstance(scheduler, SequentialLR)
    else:
        assert scheduler.T_max == int(training["epochs"])
    print("配置/优化器/调度器 OK")


def _check_checkpoint(
    path: Path,
    *,
    action_map_hash: str,
    data_version: str,
    best_metric: str,
    metric_value: float | None = None,
) -> dict:
    checkpoint = load_checkpoint(path)
    missing = [key for key in CHECKPOINT_FIELDS if key not in checkpoint]
    assert not missing, f"{path} 缺少必含字段: {missing}"
    assert "scheduler_state_dict" in checkpoint, f"{path} 缺少 scheduler_state_dict"
    assert checkpoint["action_map_hash"] == action_map_hash
    assert checkpoint["dataset_version"] == data_version
    config_payload = checkpoint["training_config"]
    assert "training" in config_payload and "model" in config_payload, (
        "training_config 应为完整合并配置"
    )
    if metric_value is not None:
        value = float(checkpoint["metrics"]["validation"][best_metric])
        assert math.isclose(value, metric_value, rel_tol=1e-6, abs_tol=1e-6), (
            value,
            metric_value,
        )
    return checkpoint


def main() -> None:
    config = load_config(CONFIG_DIR)
    _check_config(config)
    training = config["training"]
    data_root = _resolve(Path(config["data"]["processed_dir"]))
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))

    checkpoint_root = _resolve(Path(training["checkpoint_dir"]))
    latest_path = checkpoint_root / "latest" / "latest.pt"
    best_path = checkpoint_root / "best" / "best.pt"
    metric_path = checkpoint_root / "best" / "metric.json"
    training_paths = sorted((checkpoint_root / "training").glob("epoch_*.pt"))
    assert latest_path.is_file(), f"缺少 latest: {latest_path}，请先运行训练"
    assert best_path.is_file(), f"缺少 best: {best_path}"
    assert metric_path.is_file(), f"缺少 best 指标: {metric_path}"
    assert training_paths, f"缺少 training 快照: {checkpoint_root / 'training'}"

    metric_payload = json.loads(metric_path.read_text(encoding="utf-8"))
    assert metric_payload["metric"] == training["best_metric"]
    assert metric_payload["mode"] == training["best_mode"]
    metric_value = float(metric_payload["value"])

    action_hash = str(manifest["action_map_sha256"])
    data_version = dataset_version(data_root)
    _check_checkpoint(
        latest_path,
        action_map_hash=action_hash,
        data_version=data_version,
        best_metric=training["best_metric"],
    )
    best = _check_checkpoint(
        best_path,
        action_map_hash=action_hash,
        data_version=data_version,
        best_metric=training["best_metric"],
        metric_value=metric_value,
    )
    for path in training_paths:
        _check_checkpoint(
            path,
            action_map_hash=action_hash,
            data_version=data_version,
            best_metric=training["best_metric"],
        )

    model = build_model(best["model_config"])
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    with torch.no_grad():
        policy, value = model(torch.randn(2, 19, 10, 9))
    assert policy.shape == (2, int(config["model"]["policy_size"]))
    assert value.shape == (2,)
    assert torch.isfinite(policy).all() and torch.isfinite(value).all()

    archives = sorted((checkpoint_root / "best" / "archive").glob("epoch_*.pt"))
    print(
        "checkpoint 数量:",
        f"latest=1 best=1 training={len(training_paths)} archive={len(archives)}",
    )
    print(
        f"best {training['best_metric']}={metric_value:.4f} "
        f"epoch={metric_payload['epoch']} global_step={metric_payload['global_step']}"
    )
    print("Training PASS")


if __name__ == "__main__":
    main()
