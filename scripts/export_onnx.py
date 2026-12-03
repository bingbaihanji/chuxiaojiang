"""把 checkpoint 导出为 ONNX 模型与推理元数据。"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import (
    BOARD_H,
    BOARD_W,
    FEATURE_VERSION,
    NUM_CHANNELS,
)
from chuxiaojiang.network import build_model
from chuxiaojiang.training.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "current" / "current.pt"
DEFAULT_OUTPUT = ROOT / "checkpoints" / "onnx" / "current.onnx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 ONNX 推理模型")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--value-only",
        action="store_true",
        help="额外导出只输出 value 的 ONNX（搜索叶子评估用）",
    )
    parser.add_argument(
        "--actions-bin",
        type=Path,
        default=None,
        help="额外导出二进制动作表（默认 assets/action_map/actions.bin）",
    )
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _ValueOnly(torch.nn.Module):
    """ONNX 导出用的 value-only 包装，避免直接导出绑定方法。"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.model.value_only(features)


def _write_actions_bin(path: Path) -> None:
    """写出 2086 动作表：magic + size + (from_sq,to_sq) uint16。"""
    codec = ActionCodec()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(b"CXJACT01")
        handle.write(struct.pack("<I", codec.size))
        for action in range(codec.size):
            move = codec.decode(action)
            handle.write(struct.pack("<HH", move.from_sq, move.to_sq))


def export_checkpoint(
    checkpoint_path: Path,
    output: Path,
    *,
    opset: int = 17,
    value_only: bool = False,
    actions_bin: Path | None = None,
) -> dict[str, object]:
    """导出并写元数据；调用方负责路径存在性与参数校验。"""
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, NUM_CHANNELS, BOARD_H, BOARD_W, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["features"],
        output_names=["policy_logits", "value"],
        dynamic_axes={
            "features": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    metadata: dict[str, object] = {
        "format": "chuxiaojiang-onnx-v1",
        "source_checkpoint": str(checkpoint_path),
        "onnx_sha256": _sha256_file(output),
        "feature_version": int(FEATURE_VERSION),
        "action_map_hash": str(checkpoint["action_map_hash"]),
        "model_config": dict(checkpoint["model_config"]),
        "input_shape": [1, NUM_CHANNELS, BOARD_H, BOARD_W],
        "outputs": ["policy_logits", "value"],
        "opset": opset,
    }
    if value_only:
        value_output = output.with_name(output.stem + "_value.onnx")
        value_model = _ValueOnly(model).eval()
        torch.onnx.export(
            value_model,
            dummy,
            str(value_output),
            input_names=["features"],
            output_names=["value"],
            dynamic_axes={"features": {0: "batch"}, "value": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
        metadata["value_only_onnx"] = str(value_output)
        metadata["value_only_sha256"] = _sha256_file(value_output)
    if actions_bin is not None:
        _write_actions_bin(actions_bin)
        metadata["actions_bin"] = str(actions_bin)
        metadata["actions_bin_sha256"] = _sha256_file(actions_bin)

    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    args = parse_args()
    checkpoint_path = _resolve(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"缺少 checkpoint: {checkpoint_path}")
    if args.opset <= 0:
        raise SystemExit(f"opset 必须为正: {args.opset}")
    output = _resolve(args.output)
    actions_bin = (
        _resolve(args.actions_bin)
        if args.actions_bin is not None
        else ROOT / "assets" / "action_map" / "actions.bin"
    )
    metadata = export_checkpoint(
        checkpoint_path,
        output,
        opset=args.opset,
        value_only=args.value_only,
        actions_bin=actions_bin,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"ONNX: {output}")
    if args.value_only:
        print(f"Value-only ONNX: {output.with_name(output.stem + '_value.onnx')}")
    print(f"动作表: {actions_bin}")
    print(f"元数据: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
