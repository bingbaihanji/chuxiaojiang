"""阶段 7 单期闭环：自对弈生成 → 候选训练 → 竞技场晋级判定。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from loguru import logger

from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.selfplay.config import SelfPlayConfig
from chuxiaojiang.selfplay.dataset_pool import SelfPlayDatasetPool
from chuxiaojiang.selfplay.selfplay_runner import SelfPlayRunner
from chuxiaojiang.training.config import load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURRENT = ROOT / "checkpoints" / "current" / "current.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段 7 自对弈单期闭环")
    parser.add_argument("--iteration", default="001")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--time-ms", type=int, default=20)
    parser.add_argument("--max-plies", type=int, default=60)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--opening-plies", type=int, default=None)
    parser.add_argument(
        "--target-mode",
        default="best_move",
        choices=("best_move", "search_score_soft"),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-epochs", type=int, default=1)
    parser.add_argument("--promotion-games", type=int, default=100)
    parser.add_argument(
        "--promotion-mode", default="search", choices=("policy", "search")
    )
    parser.add_argument(
        "--evaluation-backend", choices=("handcrafted", "network"), default=None
    )
    parser.add_argument(
        "--promotion-evaluation-backend",
        choices=("handcrafted", "network"),
        default="network",
    )
    parser.add_argument("--promotion-time-ms", type=int, default=100)
    parser.add_argument("--promotion-opening-plies", type=int, default=0)
    parser.add_argument("--promotion-random-openings", type=int, default=0)
    parser.add_argument("--skip-promotion", action="store_true")
    parser.add_argument("--history-runs", type=int, default=None)
    parser.add_argument("--history-repeat", type=int, default=None)
    parser.add_argument("--current", type=Path, default=None)
    parser.add_argument(
        "--extra-data-root",
        type=Path,
        action="append",
        default=[],
        help="候选训练时额外混合的数据集目录，可重复（监督棋谱或历史自对弈）",
    )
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


def _run(command: list[str]) -> None:
    print("运行:", " ".join(command), flush=True)
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    subprocess.run(command, cwd=ROOT, check=True, env=environment)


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
    seed = int(config["project"]["seed"] if args.seed is None else args.seed)
    pool_config = config.get("selfplay_pool", {})
    if not isinstance(pool_config, dict):
        raise SystemExit("selfplay_pool 配置必须是对象")
    history_runs = int(
        pool_config.get("history_runs", 3)
        if args.history_runs is None
        else args.history_runs
    )
    history_repeat = int(
        pool_config.get("history_repeat", 1)
        if args.history_repeat is None
        else args.history_repeat
    )
    current = _resolve(args.current or DEFAULT_CURRENT)
    if not current.is_file():
        raise SystemExit(f"缺少 current checkpoint: {current}")
    if history_runs < 0 or history_repeat <= 0:
        raise SystemExit("history-runs 不能为负，history-repeat 必须为正")
    data_dir = ROOT / "datasets" / "selfplay" / f"iteration_{args.iteration}"
    candidate_dir = ROOT / "checkpoints" / "selfplay" / f"iteration_{args.iteration}"
    promotion_file = (
        ROOT / "logs" / "selfplay" / f"promotion_iteration_{args.iteration}.json"
    )
    if data_dir.exists() and any(data_dir.iterdir()):
        raise SystemExit(f"自对弈数据目录非空，拒绝覆盖: {data_dir}")
    if candidate_dir.exists() and any(candidate_dir.iterdir()):
        raise SystemExit(f"候选模型目录非空，拒绝覆盖: {candidate_dir}")

    selfplay = SelfPlayConfig.from_mapping(config["selfplay"])
    selfplay_overrides = {
        "games_per_iteration": args.games,
        "time_limit_ms": args.time_ms,
        "max_plies": args.max_plies,
        "max_depth": args.max_depth,
        "target_mode": args.target_mode,
    }
    if args.opening_plies is not None:
        selfplay_overrides["random_opening_plies"] = args.opening_plies
    if args.evaluation_backend is not None:
        selfplay_overrides["evaluation_backend"] = args.evaluation_backend
    selfplay = replace(selfplay, **selfplay_overrides)
    started = time.perf_counter()
    logger.info(
        "阶段 7 迭代 {} 开始：current={} games={} device={}",
        args.iteration,
        current,
        args.games,
        args.device,
    )
    evaluator = TorchEvaluator(current, device=args.device)
    runner = SelfPlayRunner(
        evaluator,
        selfplay,
        seed=seed,
        model_version=str(current),
        model_sha256=_sha256_file(current),
        run_id=f"iteration_{args.iteration}",
    )
    dataset_report = runner.run(data_dir, games=args.games)
    pool = SelfPlayDatasetPool(ROOT / "datasets" / "selfplay")
    pool_entry = pool.register(data_dir)
    history_roots = pool.recent(history_runs, exclude=[data_dir])
    print(
        "自对弈完成:",
        json.dumps(
            {key: value for key, value in dataset_report.items() if key != "manifest"},
            ensure_ascii=False,
            sort_keys=True,
        ),
    )

    logger.info("阶段 7 迭代 {}：开始候选训练（{} epoch）", args.iteration, args.train_epochs)
    train_command = [
        sys.executable,
        str(ROOT / "scripts" / "train_supervised.py"),
        "--data-root",
        str(data_dir),
        "--init-checkpoint",
        str(current),
        "--stage",
        "selfplay",
        "--checkpoint-dir",
        str(candidate_dir),
        "--epochs",
        str(args.train_epochs),
        "--batch-size",
        str(args.batch_size),
        "--workers",
        "0",
        "--device",
        args.device,
        "--seed",
        str(seed),
        "--no-tensorboard",
    ]
    manual_roots = [_resolve(path) for path in args.extra_data_root]
    extra_roots = list(manual_roots)
    for history_root in history_roots:
        if history_root.resolve() not in {path.resolve() for path in manual_roots}:
            extra_roots.extend([history_root] * history_repeat)
    for extra_root in extra_roots:
        resolved = extra_root.resolve()
        if resolved == data_dir.resolve():
            continue
        train_command.extend(["--extra-data-root", str(resolved)])
    _run(train_command)
    candidate = candidate_dir / "latest" / "latest.pt"
    if not candidate.is_file():
        raise SystemExit(f"训练未生成候选模型: {candidate}")

    decision: dict[str, object] | None = None
    if not args.skip_promotion:
        logger.info(
            "阶段 7 迭代 {}：开始晋级判定（{} 局）",
            args.iteration,
            args.promotion_games,
        )
        promotion_file.parent.mkdir(parents=True, exist_ok=True)
        promotion_command = [
            sys.executable,
            str(ROOT / "scripts" / "run_promotion.py"),
            "--candidate",
            str(candidate),
            "--current",
            str(current),
            "--games",
            str(args.promotion_games),
            "--device",
            args.device,
            "--mode",
            args.promotion_mode,
            "--time-ms",
            str(args.promotion_time_ms),
            "--evaluation-backend",
            args.promotion_evaluation_backend,
            "--random-opening-plies",
            str(args.promotion_opening_plies),
            "--random-openings",
            str(args.promotion_random_openings),
            "--output",
            str(promotion_file),
        ]
        _run(promotion_command)
        decision = json.loads(promotion_file.read_text(encoding="utf-8"))
        logger.info(
            "阶段 7 迭代 {} 晋级判定：promote={} score={}",
            args.iteration,
            decision["promote"],
            decision["score_rate"],
        )

    report = {
        "iteration": args.iteration,
        "current": str(current),
        "candidate": str(candidate),
        "dataset": {key: value for key, value in dataset_report.items() if key != "manifest"},
        "dataset_manifest": str(data_dir / "manifest.json"),
        "pool_entry": pool_entry.to_mapping(),
        "history_roots": [str(path) for path in history_roots],
        "history_repeat": history_repeat,
        "promotion": decision,
        "elapsed_s": time.perf_counter() - started,
    }
    output = ROOT / "logs" / "selfplay" / f"iteration_{args.iteration}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"报告: {output}")


if __name__ == "__main__":
    main()
