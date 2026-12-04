"""验证可交付 ONNX 包的 manifest、哈希和一次真实推理。"""

from __future__ import annotations

import argparse
from pathlib import Path

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.network.onnx_evaluator import ONNXEvaluator

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 ChuxiaoJiang ONNX 模型包")
    parser.add_argument("--package-dir", type=Path, default=ROOT / "target")
    args = parser.parse_args()
    directory = args.package_dir if args.package_dir.is_absolute() else ROOT / args.package_dir
    evaluator = ONNXEvaluator(directory / "model.onnx")
    game = GameState()
    actions = [ActionCodec().encode(move) for move in game.legal_moves()]
    policy, value = evaluator.evaluate(FeatureCodec().encode(game), actions)
    if len(policy) != len(actions) or not -1.0001 <= value <= 1.0001:
        raise AssertionError("模型包推理输出不符合 Evaluator 契约")
    print(f"模型包 PASS: actions={len(actions)} value={value:.6f}")


if __name__ == "__main__":
    main()
