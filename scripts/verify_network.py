"""阶段 3 结构验证：网络前向、动作口径、通道重建、DataLoader 与 checkpoint 往返。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import (
    BOARD_H,
    BOARD_W,
    FEATURE_VERSION,
    HALFMOVE_CLAMP,
    NUM_CHANNELS,
    restore_feature_channels,
)
from chuxiaojiang.data.loader import build_dataloader, dataset_version, list_shards
from chuxiaojiang.network import build_model
from chuxiaojiang.training.checkpoint import (
    CHECKPOINT_FIELDS,
    build_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from chuxiaojiang.training.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA_ROOT = ROOT / "datasets" / "processed"
CHECKPOINT_DIR = ROOT / "checkpoints"


def _check_model(
    config: dict,
) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor, torch.Tensor]:
    model = build_model(config["model"])
    model.eval()
    inputs = torch.randn(4, NUM_CHANNELS, BOARD_H, BOARD_W)
    with torch.no_grad():
        policy, value = model(inputs)
    assert policy.shape == (4, config["model"]["policy_size"]), policy.shape
    assert value.shape == (4,), value.shape
    assert torch.isfinite(policy).all(), "policy 含非有限值"
    assert torch.isfinite(value).all(), "value 含非有限值"
    assert float(value.abs().max()) <= 1.0, "value 超出 [-1, 1]"
    parameters = sum(item.numel() for item in model.parameters())
    assert parameters > 0
    print(f"模型参数量 {parameters:,}")
    return model, inputs, policy, value


def _check_action_and_manifest(config: dict) -> dict:
    codec = ActionCodec()
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert codec.size == config["action"]["size"] == 2086, codec.size
    assert config["model"]["policy_size"] == codec.size, config["model"]["policy_size"]
    assert config["action"]["dictionary_sha256"] == manifest["action_map_sha256"]
    assert manifest["feature_version"] == FEATURE_VERSION
    print("动作字典 size/SHA 与配置、manifest 一致")
    return manifest


def _check_feature_restore(shards: list[Path]) -> np.ndarray:
    with np.load(shards[0], allow_pickle=False) as data:
        stored = data["features"][0]
        halfmove = data["halfmove"][0]
        in_check = data["in_check"][0]
    assert int(stored[15].max()) == 0 and int(stored[16].max()) == 0, "分片通道 15/16 应为 0"
    restored = restore_feature_channels(stored, halfmove, in_check)
    assert restored.dtype == np.float32, restored.dtype
    expected_half = float(halfmove) / HALFMOVE_CLAMP
    assert np.allclose(restored[15], expected_half), "通道 15 重建不一致"
    assert np.all(restored[16] == float(in_check)), "通道 16 重建不一致"
    keep = np.ones(19, dtype=bool)
    keep[[15, 16]] = False
    assert np.array_equal(restored[keep], stored[keep].astype(np.float32)), "其余通道被改动"
    print(f"通道重建一致：halfmove={int(halfmove)}，in_check={int(in_check)}")
    return restored


def _check_dataloader(shards: list[Path], restored: np.ndarray) -> None:
    loader = build_dataloader(shards[:1], batch_size=4, num_workers=0, shuffle=False)
    batch = next(iter(loader))
    assert set(batch) == {"features", "action_id", "value", "value_valid", "tier"}, set(batch)
    assert batch["features"].shape == (4, 19, 10, 9), batch["features"].shape
    assert batch["features"].dtype == torch.float32, batch["features"].dtype
    assert torch.equal(batch["features"][0], torch.from_numpy(restored)), "batch 首条特征不一致"
    assert batch["action_id"].dtype == torch.long
    assert int(batch["action_id"].min()) >= 0
    assert int(batch["action_id"].max()) < 2086
    assert batch["value"].dtype == torch.float32
    assert float(batch["value"].abs().max()) <= 1.0
    assert set(int(item) for item in torch.unique(batch["value_valid"])) <= {0, 1}
    assert set(int(item) for item in torch.unique(batch["tier"])) <= {0, 1}
    print("DataLoader batch 字段/形状/取值范围一致")


def _check_checkpoint(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    policy: torch.Tensor,
    value: torch.Tensor,
    config: dict,
    manifest: dict,
) -> None:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["optimizer"]["learning_rate"]),
        weight_decay=float(config["training"]["optimizer"]["weight_decay"]),
    )
    checkpoint = build_checkpoint(
        model,
        optimizer,
        epoch=0,
        global_step=0,
        model_config=config["model"],
        training_config=config,
        metrics={"policy_loss": 1.0},
        action_map_hash=manifest["action_map_sha256"],
        dataset_version=dataset_version(DATA_ROOT),
        seed=int(config["project"]["seed"]),
    )
    assert set(CHECKPOINT_FIELDS) <= set(checkpoint), set(CHECKPOINT_FIELDS) - set(checkpoint)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHECKPOINT_DIR) as temporary:
        path = Path(temporary) / "verify.pt"
        save_checkpoint(path, checkpoint)
        assert not path.with_name(path.name + ".tmp").exists(), "存在残留临时文件"
        loaded = load_checkpoint(path)
        assert set(CHECKPOINT_FIELDS) <= set(loaded), set(CHECKPOINT_FIELDS) - set(loaded)
        rebuilt = build_model(loaded["model_config"])
        rebuilt.load_state_dict(loaded["model_state_dict"])
        rebuilt.eval()
        rebuilt_optimizer = torch.optim.AdamW(
            rebuilt.parameters(),
            lr=float(config["training"]["optimizer"]["learning_rate"]),
            weight_decay=float(config["training"]["optimizer"]["weight_decay"]),
        )
        rebuilt_optimizer.load_state_dict(loaded["optimizer_state_dict"])
        with torch.no_grad():
            new_policy, new_value = rebuilt(inputs)
        assert torch.equal(policy, new_policy), "checkpoint 往返 policy 输出不一致"
        assert torch.equal(value, new_value), "checkpoint 往返 value 输出不一致"
    print(f"checkpoint 往返一致（{len(CHECKPOINT_FIELDS)} 个必含字段齐全）")


def main() -> None:
    config = load_config(CONFIG_DIR)
    shards = list_shards(DATA_ROOT, "train")
    assert shards, "train 分片为空"

    model, inputs, policy, value = _check_model(config)
    manifest = _check_action_and_manifest(config)
    restored = _check_feature_restore(shards)
    _check_dataloader(shards, restored)
    _check_checkpoint(model, inputs, policy, value, config, manifest)
    print("Network PASS")


if __name__ == "__main__":
    main()
