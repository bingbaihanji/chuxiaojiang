"""阶段 3 验收：小子集过拟合，验证模型/损失/DataLoader 可优化且 Top-1 饱和。"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from chuxiaojiang.data.loader import build_dataloader, list_shards
from chuxiaojiang.network import build_model
from chuxiaojiang.training.config import load_config
from chuxiaojiang.training.losses import LossWeights, compute_loss

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
CHECKPOINT_DIR = ROOT / "checkpoints"
MIN_A_VALID = 256
POLICY_LOSS_RATIO = 0.5
VALUE_LOSS_RATIO = 0.5
MIN_TOP1 = 0.95


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="小子集过拟合验证")
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "datasets" / "processed"
    )
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def make_subset(source: Path, count: int, seed: int, output: Path) -> int:
    """从单个分片随机抽取固定子集，返回 A 层有效 value 样本数。"""
    with np.load(source, allow_pickle=False) as data:
        total = int(data["features"].shape[0])
        if count > total:
            raise ValueError(f"子集样本数 {count} 超过分片样本数 {total}")
        indices = np.sort(np.random.default_rng(seed).choice(total, size=count, replace=False))
        arrays = {name: data[name][indices] for name in data.files}
    a_valid = int(((arrays["tiers"] == 0) & (arrays["value_valid"] == 1)).sum())
    if a_valid < MIN_A_VALID:
        raise ValueError(f"A 层有效 value 样本仅 {a_valid} 条，低于 {MIN_A_VALID}")
    np.savez(output, **arrays)
    return a_valid


def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    weights: LossWeights,
) -> tuple[float, float, float, float]:
    """返回 (policy CE, Top-1, 加权 value MSE, 有效 value 权重和)。"""
    model.eval()
    policy_sum = 0.0
    correct = 0
    total = 0
    value_sum = 0.0
    value_weight = 0.0
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            action_ids = batch["action_id"].to(device)
            targets = batch["value"].to(device)
            valid = batch["value_valid"].to(device)
            tiers = batch["tier"].to(device)
            logits, values = model(features)
            policy_sum += float(functional.cross_entropy(logits, action_ids, reduction="sum"))
            correct += int((logits.argmax(dim=1) == action_ids).sum())
            total += int(action_ids.shape[0])
            tier_weights = torch.tensor(
                weights.tier_value_weights, device=device, dtype=values.dtype
            )
            sample_weight = valid.to(values.dtype) * tier_weights[tiers.long()]
            value_sum += float(((values - targets) ** 2 * sample_weight).sum())
            value_weight += float(sample_weight.sum())
    policy_loss = policy_sum / total
    top1 = correct / total
    value_loss = value_sum / value_weight if value_weight > 0.0 else 0.0
    return policy_loss, top1, value_loss, value_weight


def train_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    weights: LossWeights,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    gradient_clip: float,
) -> tuple[float, float]:
    """训练一个 epoch，返回平均总损失与 policy 损失。"""
    model.train()
    total_loss = 0.0
    policy_loss = 0.0
    batches = 0
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        action_ids = batch["action_id"].to(device, non_blocking=True)
        targets = batch["value"].to(device, non_blocking=True)
        valid = batch["value_valid"].to(device, non_blocking=True)
        tiers = batch["tier"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, values = model(features)
            result = compute_loss(
                logits, values, action_ids, targets, valid, tiers, weights
            )
        scaler.scale(result.total).backward()
        if gradient_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(result.total.detach())
        policy_loss += float(result.policy.detach())
        batches += 1
    return total_loss / batches, policy_loss / batches


def main() -> None:
    args = parse_args()
    config = load_config(CONFIG_DIR)
    seed = int(config["project"]["seed"] if args.seed is None else args.seed)
    batch_size = int(
        config["training"]["batch_size"] if args.batch_size is None else args.batch_size
    )
    if args.samples <= 0 or args.epochs <= 0:
        raise ValueError("samples/epochs 必须为正")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    use_amp = device.type == "cuda" and bool(config["training"]["mixed_precision"])
    amp_dtype_name = str(config["training"]["mixed_precision_dtype"]).lower()
    amp_dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    if amp_dtype_name not in amp_dtypes:
        raise ValueError(f"不支持的 mixed_precision_dtype: {amp_dtype_name!r}")
    amp_dtype = amp_dtypes[amp_dtype_name]

    shards = list_shards(args.data_root, "train")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHECKPOINT_DIR) as temporary:
        subset_path = Path(temporary) / "subset.npz"
        a_valid = make_subset(shards[0], args.samples, seed, subset_path)
        print(f"子集 {args.samples} 条（A 层有效 value {a_valid} 条），device={device}")

        model = build_model(config["model"]).to(device)
        weights = LossWeights(
            policy=float(config["training"]["policy_weight"]),
            value=float(config["training"]["value_weight"]),
            tier_value_weights=(
                float(config["data"]["value_loss_weight"]["A"]),
                float(config["data"]["value_loss_weight"]["B"]),
            ),
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["training"]["optimizer"]["learning_rate"]),
            weight_decay=float(config["training"]["optimizer"]["weight_decay"]),
        )
        # bfloat16 与 float32 同指数范围，无需梯度缩放；仅 float16 启用 scaler。
        scaler = torch.amp.GradScaler(
            "cuda", enabled=use_amp and amp_dtype == torch.float16
        )
        gradient_clip = float(config["training"]["gradient_clip"])

        train_loader = build_dataloader(
            [subset_path],
            batch_size=batch_size,
            num_workers=args.workers,
            shuffle=True,
            seed=seed,
        )
        eval_loader = build_dataloader(
            [subset_path],
            batch_size=batch_size,
            num_workers=args.workers,
            shuffle=False,
            seed=seed,
        )
        initial_policy, initial_top1, initial_value, initial_weight = evaluate(
            model, eval_loader, device, weights
        )
        print(
            f"初始  policy={initial_policy:.4f} top1={initial_top1:.4f} "
            f"value={initial_value:.4f} valid_weight={initial_weight:.0f}"
        )

        for epoch in range(args.epochs):
            train_loader.dataset.set_epoch(epoch)
            mean_total, mean_policy = train_epoch(
                model,
                train_loader,
                optimizer,
                scaler,
                device,
                weights,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                gradient_clip=gradient_clip,
            )
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"epoch {epoch + 1}/{args.epochs} loss={mean_total:.4f} "
                    f"policy={mean_policy:.4f}"
                )

        final_policy, final_top1, final_value, final_weight = evaluate(
            model, eval_loader, device, weights
        )
        print(
            f"最终  policy={final_policy:.4f} top1={final_top1:.4f} "
            f"value={final_value:.4f} valid_weight={final_weight:.0f}"
        )

        if final_policy >= initial_policy * POLICY_LOSS_RATIO:
            raise SystemExit(
                f"policy loss 未达减半目标: {initial_policy:.4f} -> {final_policy:.4f}"
            )
        if final_top1 < MIN_TOP1:
            raise SystemExit(f"Top-1 未达 {MIN_TOP1}: {final_top1:.4f}")
        if (
            final_weight > 0.0
            and initial_value > 0.0
            and final_value >= initial_value * VALUE_LOSS_RATIO
        ):
            raise SystemExit(
                f"value loss 未达减半目标: {initial_value:.4f} -> {final_value:.4f}"
            )

    print("Overfit PASS")


if __name__ == "__main__":
    main()
