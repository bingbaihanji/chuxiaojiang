"""阶段 7 自对弈生成入口：使用 current 模型生成搜索增强数据集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from loguru import logger

from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.selfplay.config import SelfPlayConfig
from chuxiaojiang.selfplay.selfplay_runner import SelfPlayRunner
from chuxiaojiang.training.config import load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "current" / "current.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自对弈数据集生成")
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--time-ms", type=int, default=None)
    parser.add_argument("--max-plies", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--opening-plies", type=int, default=None)
    parser.add_argument(
        "--target-mode",
        default=None,
        choices=("best_move", "search_score_soft"),
    )
    parser.add_argument("--validation-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _configure_console() -> None:
    """Windows 控制台/IDEA 终端统一使用 UTF-8，避免中文日志乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    _configure_console()
    args = parse_args()
    config = load_config(ROOT / "configs")
    selfplay_config = SelfPlayConfig.from_mapping(config["selfplay"])
    seed = int(config["project"]["seed"] if args.seed is None else args.seed)
    checkpoint = _resolve(args.checkpoint or DEFAULT_CHECKPOINT)
    if not checkpoint.is_file():
        raise SystemExit(f"缺少 checkpoint: {checkpoint}")
    output = _resolve(args.output)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖: {output}")

    overrides = {}
    for name, value in (
        ("games_per_iteration", args.games),
        ("time_limit_ms", args.time_ms),
        ("max_plies", args.max_plies),
        ("max_depth", args.max_depth),
        ("random_opening_plies", args.opening_plies),
        ("target_mode", args.target_mode),
        ("validation_fraction", args.validation_fraction),
    ):
        if value is not None:
            overrides[name] = value
    if overrides:
        selfplay_config = replace(selfplay_config, **overrides)
    if not selfplay_config.enabled:
        print("selfplay.enabled=false，仍按显式命令执行本次生成")

    started = time.perf_counter()
    logger.info(
        "自对弈入口：checkpoint={} device={} seed={}",
        checkpoint,
        args.device,
        seed,
    )
    evaluator = TorchEvaluator(checkpoint, device=args.device)
    runner = SelfPlayRunner(
        evaluator,
        selfplay_config,
        seed=seed,
        model_version=str(checkpoint),
        model_sha256=_sha256_file(checkpoint),
        run_id=args.run_id or output.name,
    )
    report = runner.run(output, games=selfplay_config.games_per_iteration)
    report["checkpoint"] = str(checkpoint)
    report["output"] = str(output)
    report["elapsed_s"] = time.perf_counter() - started
    logger.info(
        "自对弈数据集已写出：{} 局，{} 条样本，耗时 {:.1f}s",
        report["games"],
        report["samples"],
        report["elapsed_s"],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
