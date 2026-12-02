"""阶段 5 初步对局：Alpha-Beta（手工评估 + NN 排序） vs 纯策略网络。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import RED
from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "best" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="搜索 vs 纯策略网络初步对局")
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--time-ms", type=int, default=500)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--random-plies", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--opponent", default="policy", choices=("policy", "random"))
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _policy_move(
    game: GameState,
    evaluator: TorchEvaluator,
    feature_codec: FeatureCodec,
    action_codec: ActionCodec,
) -> Move | None:
    legal = game.legal_moves()
    if not legal:
        return None
    features = feature_codec.encode(game)
    actions = [action_codec.encode(move) for move in legal]
    policy, _value = evaluator.evaluate(features, actions)
    return legal[int(np.argmax(policy))]


def play_game(
    search_color: int,
    *,
    evaluator: TorchEvaluator,
    feature_codec: FeatureCodec,
    action_codec: ActionCodec,
    search_engine: SearchEngine,
    search_config: SearchConfig,
    random_plies: int,
    rng: random.Random,
    max_plies: int,
    opponent: str = "policy",
) -> tuple[str, int, list[str]]:
    game = GameState(START_FEN)
    for ply in range(max_plies):
        status = game.game_status()
        if status.result != GameResult.ONGOING:
            return status.result.value, ply, game.iccs_moves()
        if ply < random_plies:
            move = rng.choice(game.legal_moves())
        elif game.board.side_to_move == search_color:
            move = search_engine.search(game, search_config).best_move
        elif opponent == "random":
            move = rng.choice(game.legal_moves())
        else:
            move = _policy_move(game, evaluator, feature_codec, action_codec)
        if move is None:
            break
        game.make_move(move)
    status = game.game_status()
    return status.result.value, max_plies, game.iccs_moves()


def main() -> None:
    args = parse_args()
    if not CHECKPOINT.is_file():
        raise SystemExit(f"缺少 checkpoint: {CHECKPOINT}")
    if args.games <= 0 or args.time_ms <= 0 or args.max_plies <= 0:
        raise SystemExit("games/time-ms/max-plies 必须为正")
    evaluator = TorchEvaluator(CHECKPOINT, device=args.device)
    feature_codec = FeatureCodec()
    action_codec = ActionCodec()
    search_config = SearchConfig(
        max_depth=12,
        time_limit_ms=args.time_ms,
        max_nodes=None,
        transposition_table_mb=64,
        quiescence=True,
        quiescence_max_depth=2,
        policy_ordering=True,
    )
    search_engine = SearchEngine(evaluator)
    rng = random.Random(args.seed)
    wins = losses = draws = 0
    for index in range(args.games):
        search_color = RED if index % 2 == 0 else -RED
        result, plies, moves = play_game(
            search_color,
            evaluator=evaluator,
            feature_codec=feature_codec,
            action_codec=action_codec,
            search_engine=search_engine,
            search_config=search_config,
            random_plies=args.random_plies,
            rng=rng,
            max_plies=args.max_plies,
            opponent=args.opponent,
        )
        if result in ("draw", "ongoing"):
            draws += 1
        elif result == ("red_win" if search_color == RED else "black_win"):
            wins += 1
        else:
            losses += 1
        color = "红" if search_color == RED else "黑"
        print(f"game {index + 1}: 搜索执{color} result={result} plies={plies}")
        if args.verbose:
            print("  " + " ".join(moves))
    score = wins + 0.5 * draws
    print(f"搜索 {wins} 胜 / {losses} 负 / {draws} 和，score={score:.1f}/{args.games}")
    print(f"胜率（含和棋半分）={score / args.games:.3f}")


if __name__ == "__main__":
    main()
