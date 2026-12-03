"""ONNX 导出自检：导出 checkpoint，并与 TorchEvaluator 对齐 policy/value。"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.network.onnx_evaluator import ONNXEvaluator

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "current" / "current.pt"
sys.path.insert(0, str(ROOT / "scripts"))
from export_onnx import export_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX/Torch 对齐自检")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    checkpoint = (
        args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    )
    if not checkpoint.is_file():
        raise SystemExit(f"缺少 checkpoint: {checkpoint}")
    with tempfile.TemporaryDirectory(dir=ROOT / "logs") as temporary:
        output = Path(temporary) / "current.onnx"
        export_checkpoint(checkpoint, output, opset=17)
        onnx_evaluator = ONNXEvaluator(output)

        game = GameState(START_FEN)
        features = FeatureCodec().encode(game)
        actions = [ActionCodec().encode(move) for move in game.legal_moves()]
        torch_policy, torch_value = TorchEvaluator(
            checkpoint, device="cpu"
        ).evaluate(features, actions)
        onnx_policy, onnx_value = onnx_evaluator.evaluate(features, actions)

        if not np.allclose(torch_policy, onnx_policy, atol=1e-4, rtol=1e-4):
            raise AssertionError(
                f"ONNX policy 与 Torch 不一致: max={np.abs(torch_policy - onnx_policy).max()}"
            )
        if abs(torch_value - onnx_value) > 1e-4:
            raise AssertionError(
                f"ONNX value 与 Torch 不一致: torch={torch_value} onnx={onnx_value}"
            )
        print(
            f"ONNX 对齐 OK：max_policy_diff="
            f"{np.abs(torch_policy - onnx_policy).max():.6f} "
            f"value={onnx_value:.6f}"
        )
    print("ONNX PASS")


if __name__ == "__main__":
    main()
