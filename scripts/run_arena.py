"""阶段 6 正式竞技场入口：搜索 vs 纯策略网络/随机基线。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from chuxiaojiang.evaluation.arena import run_match
from chuxiaojiang.evaluation.benchmark import (
    OPENING_LINES,
    PolicyPlayer,
    RandomPlayer,
    SearchPlayer,
)
from chuxiaojiang.evaluation.elo import elo_difference, wilson_interval
from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "best" / "best.pt"
OUTPUT_DIR = ROOT / "logs" / "arena"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="正式对弈竞技场")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--time-ms", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--opponent", default="policy", choices=("policy", "random"))
    parser.add_argument(
        "--evaluation-backend", default="network", choices=("handcrafted", "network")
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or CHECKPOINT
    if not checkpoint.is_file():
        raise SystemExit(f"缺少 checkpoint: {checkpoint}")
    if args.games <= 0 or args.time_ms <= 0 or args.max_plies <= 0:
        raise SystemExit("games/time-ms/max-plies 必须为正")

    started = time.perf_counter()
    evaluator = TorchEvaluator(checkpoint, device=args.device)
    search_engine = SearchEngine(evaluator)
    search_player = SearchPlayer(
        search_engine,
        SearchConfig(
            max_depth=12,
            time_limit_ms=args.time_ms,
            max_nodes=None,
            transposition_table_mb=64,
            quiescence=True,
            quiescence_max_depth=2,
            policy_ordering=True,
            evaluation_backend=args.evaluation_backend,
        ),
        name="search",
    )
    if args.opponent == "policy":
        opponent = PolicyPlayer(evaluator, name="policy")
    else:
        opponent = RandomPlayer(name="random", seed=args.seed)

    result = run_match(
        search_player,
        opponent,
        games=args.games,
        openings=OPENING_LINES,
        max_plies=args.max_plies,
        time_ms=args.time_ms,
        seed=args.seed,
    )
    lower, upper = wilson_interval(result.score_rate, result.games)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "time_ms": args.time_ms,
        "max_plies": args.max_plies,
        "seed": args.seed,
        "opponent": args.opponent,
        "evaluation_backend": args.evaluation_backend,
        "checkpoint": str(checkpoint),
        "elapsed_s": time.perf_counter() - started,
        "match": result.as_dict(),
        "score_ci": [lower, upper],
        "elo_difference": elo_difference(result.score_rate),
    }
    output = args.output or (
        OUTPUT_DIR
        / f"search_vs_{args.opponent}_{result.games}g_{args.time_ms}ms_seed{args.seed}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"报告: {output}")


if __name__ == "__main__":
    main()
