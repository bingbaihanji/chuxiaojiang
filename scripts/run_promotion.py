"""candidate→current 晋级判定入口（只决策，不覆盖模型）。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from chuxiaojiang.evaluation.benchmark import (
    OPENING_LINES,
    PolicyPlayer,
    SearchPlayer,
    build_random_openings,
)
from chuxiaojiang.evaluation.tournament import decide_promotion
from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="模型晋级判定")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--time-ms", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--mode", default="search", choices=("policy", "search"))
    parser.add_argument(
        "--evaluation-backend",
        default="network",
        choices=("handcrafted", "network"),
        help="search 模式的叶节点评估后端",
    )
    parser.add_argument("--random-opening-plies", type=int, default=0)
    parser.add_argument("--random-openings", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    args = parse_args()
    candidate_path = _resolve(args.candidate)
    current_path = _resolve(args.current)
    for path in (candidate_path, current_path):
        if not path.is_file():
            raise SystemExit(f"缺少 checkpoint: {path}")

    openings = list(OPENING_LINES)
    if args.random_openings > 0:
        openings.extend(
            build_random_openings(
                args.random_openings,
                plies=args.random_opening_plies,
                seed=args.seed,
            )
        )
    if not openings:
        raise SystemExit("晋级判定至少需要一条开局")

    candidate_evaluator = TorchEvaluator(candidate_path, device=args.device)
    current_evaluator = TorchEvaluator(current_path, device=args.device)
    if args.mode == "policy":
        candidate = PolicyPlayer(candidate_evaluator, name="candidate_policy")
        current = PolicyPlayer(current_evaluator, name="current_policy")
        time_ms = 1
    else:
        config = SearchConfig(
            max_depth=12,
            time_limit_ms=args.time_ms,
            max_nodes=None,
            transposition_table_mb=64,
            quiescence=True,
            quiescence_max_depth=2,
            policy_ordering=True,
            evaluation_backend=args.evaluation_backend,
        )
        candidate = SearchPlayer(
            SearchEngine(candidate_evaluator), config, name="candidate_search"
        )
        current = SearchPlayer(
            SearchEngine(current_evaluator), config, name="current_search"
        )
        time_ms = args.time_ms

    decision = decide_promotion(
        candidate,
        current,
        openings=openings,
        games=args.games,
        max_plies=args.max_plies,
        time_ms=time_ms,
        seed=args.seed,
    )
    payload = asdict(decision)
    payload["mode"] = args.mode
    payload["evaluation_backend"] = (
        args.evaluation_backend if args.mode == "search" else "policy_only"
    )
    payload["openings"] = len(openings)
    payload["random_openings"] = args.random_openings
    payload["random_opening_plies"] = args.random_opening_plies
    payload["candidate_checkpoint"] = str(candidate_path)
    payload["current_checkpoint"] = str(current_path)
    output = args.output or (
        ROOT
        / "logs"
        / "arena"
        / f"promotion_{args.mode}_{args.games}g_seed{args.seed}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"报告: {output}")


if __name__ == "__main__":
    main()
