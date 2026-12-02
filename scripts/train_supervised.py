"""配置驱动的监督学习训练入口。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.tensorboard import SummaryWriter

from chuxiaojiang.codec.feature_codec import FEATURE_VERSION
from chuxiaojiang.data.loader import (
    build_dataloader,
    combined_dataset_version,
    list_shards,
)
from chuxiaojiang.network import build_model
from chuxiaojiang.network.model_registry import ModelRegistry
from chuxiaojiang.training.checkpoint import load_checkpoint
from chuxiaojiang.training.config import load_config
from chuxiaojiang.training.losses import LossWeights
from chuxiaojiang.training.optimizer import build_optimizer
from chuxiaojiang.training.scheduler import build_scheduler
from chuxiaojiang.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="监督学习基线训练")
    parser.add_argument("--data-root", type=Path, default=None, help="主数据集目录")
    parser.add_argument(
        "--extra-data-root",
        type=Path,
        action="append",
        default=[],
        help="额外数据集目录，可重复；用于监督数据与自对弈数据混合训练",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="覆盖 optimizer.learning_rate（微调旧模型时可降低）",
    )
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--val-max-batches", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--stage",
        default="supervised",
        choices=("supervised", "selfplay", "search_enhanced"),
    )
    parser.add_argument("--no-tensorboard", action="store_true")
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _load_manifest(data_root: Path) -> dict[str, Any]:
    path = data_root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"数据集清单不存在: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "action_map_sha256" not in payload:
        raise ValueError(f"数据集清单格式非法: {path}")
    return payload


def main() -> None:
    args = parse_args()
    config = load_config(CONFIG_DIR)
    training_config = config["training"]
    seed = int(config["project"]["seed"] if args.seed is None else args.seed)
    primary_data_root = _resolve(
        Path(args.data_root)
        if args.data_root is not None
        else Path(config["data"]["processed_dir"])
    )
    data_roots = [primary_data_root] + [
        _resolve(path) for path in args.extra_data_root
    ]
    epochs = int(training_config["epochs"] if args.epochs is None else args.epochs)
    if epochs <= 0:
        raise ValueError(f"epochs 必须为正: {epochs}")
    batch_size = int(
        training_config["batch_size"] if args.batch_size is None else args.batch_size
    )
    if args.learning_rate is not None:
        if args.learning_rate <= 0.0:
            raise ValueError(f"learning_rate 必须为正: {args.learning_rate}")
        training_config = copy.deepcopy(training_config)
        training_config["optimizer"]["learning_rate"] = args.learning_rate
    workers = int(training_config["workers"] if args.workers is None else args.workers)
    device = _device(args.device)

    # checkpoint 记录实际生效配置，而不是仅记录 YAML 默认值。
    effective_config = copy.deepcopy(config)
    effective_training = effective_config["training"]
    effective_training["stage"] = args.stage
    effective_training["epochs"] = epochs
    effective_training["batch_size"] = batch_size
    effective_training["workers"] = workers
    if args.learning_rate is not None:
        effective_training["optimizer"]["learning_rate"] = args.learning_rate
    if args.max_batches is not None:
        effective_training["max_batches"] = args.max_batches
    if args.val_max_batches is not None:
        effective_training["val_max_batches"] = args.val_max_batches

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    train_shards = [
        shard for root in data_roots for shard in list_shards(root, "train")
    ]
    val_shards = [
        shard for root in data_roots for shard in list_shards(root, "validation")
    ]
    train_loader = build_dataloader(
        train_shards,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=True,
        seed=seed,
    )
    val_loader = build_dataloader(
        val_shards,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
        seed=seed,
    )

    model = build_model(config["model"]).to(device)
    optimizer = build_optimizer(model, training_config)
    scheduler = build_scheduler(optimizer, training_config, epochs)
    loss_weights = LossWeights(
        policy=float(training_config["policy_weight"]),
        value=float(training_config["value_weight"]),
        tier_value_weights=(
            float(config["data"]["value_loss_weight"]["A"]),
            float(config["data"]["value_loss_weight"]["B"]),
        ),
    )
    registry_root = (
        _resolve(args.checkpoint_dir)
        if args.checkpoint_dir is not None
        else _resolve(Path(training_config["checkpoint_dir"]))
    )
    effective_training["checkpoint_dir"] = str(registry_root)
    registry = ModelRegistry(
        registry_root,
        best_metric=str(training_config["best_metric"]),
        best_mode=str(training_config["best_mode"]),
    )
    manifests = [_load_manifest(root) for root in data_roots]
    manifest = manifests[0]
    for index, item in enumerate(manifests):
        if int(item.get("feature_version", -1)) != FEATURE_VERSION:
            raise ValueError(
                f"数据集 {data_roots[index]} 的特征版本与当前 "
                f"{FEATURE_VERSION} 不一致"
            )
        if item["action_map_sha256"] != manifest["action_map_sha256"]:
            raise ValueError(
                f"数据集 {data_roots[index]} 的动作字典指纹与主数据集不一致"
            )
    data_version = combined_dataset_version(data_roots)
    logger.info("训练数据集：{} 个目录，version={}", len(data_roots), data_version)
    if args.resume is not None and args.init_checkpoint is not None:
        raise ValueError("--resume 与 --init-checkpoint 不能同时使用")
    start_epoch = 0
    global_step = 0
    if args.init_checkpoint is not None:
        init_path = _resolve(args.init_checkpoint)
        init_checkpoint = load_checkpoint(init_path, map_location=device)
        if init_checkpoint["model_config"] != config["model"]:
            raise ValueError("初始化 checkpoint 的模型配置与当前配置不一致")
        if init_checkpoint["action_map_hash"] != manifest["action_map_sha256"]:
            raise ValueError("初始化 checkpoint 的动作字典指纹不一致")
        if int(init_checkpoint["feature_version"]) != int(manifest["feature_version"]):
            raise ValueError("初始化 checkpoint 的特征版本与数据集不一致")
        model.load_state_dict(init_checkpoint["model_state_dict"])
        global_step = int(init_checkpoint["global_step"])
        logger.info(
            "从 {} 初始化模型权重（新数据集、优化器重置）：global_step={}",
            init_path,
            global_step,
        )
    if args.resume is not None:
        resume_path = _resolve(args.resume)
        checkpoint = load_checkpoint(resume_path, map_location=device)
        if checkpoint["model_config"] != config["model"]:
            raise ValueError("续训 checkpoint 的模型配置与当前配置不一致")
        if checkpoint["action_map_hash"] != manifest["action_map_sha256"]:
            raise ValueError("续训 checkpoint 的动作字典指纹不一致")
        if checkpoint["dataset_version"] != data_version:
            raise ValueError("续训 checkpoint 的数据集版本不一致")
        resume_epochs = int(checkpoint["training_config"]["training"]["epochs"])
        if resume_epochs != epochs:
            raise ValueError(
                f"续训 checkpoint 的 epochs={resume_epochs} 与本次 {epochs} 不一致"
            )
        if "scheduler_state_dict" not in checkpoint:
            raise ValueError("续训 checkpoint 缺少 scheduler_state_dict")
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["global_step"])
        if start_epoch >= epochs:
            raise ValueError(f"续训 checkpoint epoch={start_epoch} 已达/超过目标 {epochs}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logger.info("从 {} 续训：epoch={} global_step={}", resume_path, start_epoch, global_step)

    writer = None
    if not args.no_tensorboard:
        writer = SummaryWriter(
            log_dir=str(
                _resolve(Path(training_config["log_dir"]))
                / str(training_config["run_name"])
            )
        )

    trainer = Trainer(
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        loss_weights=loss_weights,
        model_config=config["model"],
        training_config=effective_config,
        registry=registry,
        action_map_hash=str(manifest["action_map_sha256"]),
        dataset_version=data_version,
        seed=seed,
        device=device,
        writer=writer,
        global_step=global_step,
    )
    try:
        history = trainer.fit(
            epochs,
            start_epoch=start_epoch,
            max_batches=args.max_batches,
            val_max_batches=args.val_max_batches,
        )
    finally:
        if writer is not None:
            writer.close()

    last = history[-1]
    summary = {
        "epoch": last.epoch,
        "global_step": last.global_step,
        "train": last.train,
        "validation": last.validation,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    logger.info("训练完成，best 指标: {}", registry.best_metrics())


if __name__ == "__main__":
    main()
