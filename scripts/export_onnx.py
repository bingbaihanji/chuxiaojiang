"""把 checkpoint 导出为 ONNX 模型与推理元数据。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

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
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_checkpoint(
    checkpoint_path: Path,
    output: Path,
    *,
    opset: int = 17,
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

    metadata = {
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
    metadata = export_checkpoint(checkpoint_path, output, opset=args.opset)
    print(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"ONNX: {output}")
    print(f"元数据: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
