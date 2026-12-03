"""阶段 5 搜索验证：手工评估、置换表、杀棋、超时回退与可选 NN 排序。"""

from __future__ import annotations

import time
from pathlib import Path

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.fen import START_FEN, parse_fen
from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.move_generator import generate_legal
from chuxiaojiang.core.piece import BLACK
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.notation.iccs import square_index
from chuxiaojiang.search.constants import MATE_THRESHOLD
from chuxiaojiang.search.evaluation import evaluate
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine
from chuxiaojiang.search.transposition_table import TranspositionTable, TTFlag
from chuxiaojiang.training.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "best" / "best.pt"
MATE_FEN = "4k4/9/9/9/9/9/9/5R3/3R3R1/3K5 w - - 0 1"


def _check_evaluation() -> None:
    board = parse_fen(START_FEN)
    assert evaluate(board) == 0, evaluate(board)
    black_rook_square = square_index(0, 9)
    board.squares[black_rook_square] = 0
    board.recompute_zobrist()
    red_eval = evaluate(board)
    board.side_to_move = BLACK
    board.recompute_zobrist()
    black_eval = evaluate(board)
    assert red_eval > 0 and black_eval < 0, (red_eval, black_eval)
    assert abs(red_eval + black_eval) == 0
    print(f"评估 OK：起始 0，去黑车红视角 {red_eval}，黑视角 {black_eval}")


def _check_tt() -> None:
    table = TranspositionTable(size_mb=1)
    table.store(42, 2, 10, TTFlag.EXACT, None)
    entry = table.probe(42)
    assert entry is not None and entry.score == 10
    table.store(42, 1, 20, TTFlag.EXACT, None)
    assert table.probe(42).score == 10  # 浅层不得覆盖深层
    table.store(43, 1, 30, TTFlag.LOWER, None)
    assert table.probe(43) is not None
    print("置换表 OK")


def _check_perpetual_check() -> None:
    fen = "4k4/9/9/9/4R4/9/9/9/9/5K3 b - - 0 1"
    moves = ("e9d9", "e5d5", "d9e9", "d5e5", "e9d9", "e5d5", "d9e9", "d5e5")
    game = GameState(fen)
    for text in moves:
        move = Move.from_iccs(text)
        assert move in game.legal_moves(), text
        game.make_move(move)
    status = game.game_status()
    assert status.result == GameResult.BLACK_WIN, status
    assert status.reason == "perpetual_check", status
    print("长将判定 OK：红方连续将军判负")


def _check_mate() -> None:
    game = GameState(MATE_FEN)
    engine = SearchEngine()
    config = SearchConfig(
        max_depth=3,
        time_limit_ms=None,
        max_nodes=10000,
        transposition_table_mb=4,
        quiescence=True,
        quiescence_max_depth=2,
        policy_ordering=False,
    )
    result = engine.search(game, config)
    assert result.best_move is not None and result.score >= MATE_THRESHOLD, result
    move = result.best_move
    game.make_move(move)
    assert is_in_check(game.board)
    assert not game.legal_moves()
    game.unmake_move()
    assert game.fen() == MATE_FEN and not game.moves and not game.undo_stack
    print(f"杀棋 OK：{move.iccs()} score={result.score} depth={result.depth}")


def _check_clock() -> None:
    game = GameState(START_FEN)
    engine = SearchEngine()
    config = SearchConfig(
        max_depth=10,
        time_limit_ms=100,
        max_nodes=None,
        transposition_table_mb=4,
        quiescence=True,
        quiescence_max_depth=2,
        policy_ordering=False,
    )
    started = time.perf_counter()
    result = engine.search(game, config)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert result.best_move is not None
    assert result.depth >= 1
    assert elapsed_ms < 1500.0, elapsed_ms
    assert game.fen() == START_FEN and not game.moves and not game.undo_stack
    print(f"限时 OK：{elapsed_ms:.1f}ms depth={result.depth} nodes={result.nodes}")


def _check_node_cap() -> None:
    game = GameState(START_FEN)
    engine = SearchEngine()
    config = SearchConfig(
        max_depth=10,
        time_limit_ms=None,
        max_nodes=50,
        transposition_table_mb=4,
        quiescence=True,
        quiescence_max_depth=2,
        policy_ordering=False,
    )
    result = engine.search(game, config)
    assert result.best_move is not None
    assert result.nodes <= 51, result.nodes
    assert game.fen() == START_FEN and not game.moves and not game.undo_stack
    print(f"节点上限 OK：nodes={result.nodes} fallback={result.fallback}")


def _check_config() -> None:
    config = load_config()
    search_config = SearchConfig.from_mapping(config["search"])
    assert search_config.max_depth == 12
    assert search_config.max_nodes is None
    assert search_config.quiescence_max_depth == 4
    assert search_config.evaluation_backend == "handcrafted"
    assert search_config.aspiration_window_cp == 50
    orderer = MoveOrderer()
    board = parse_fen(START_FEN)
    moves = orderer.order(generate_legal(board), board)
    assert len(moves) == 44
    print(f"配置/排序 OK：max_depth={search_config.max_depth}")


def _check_persistent_tt() -> None:
    game = GameState(START_FEN)
    engine = SearchEngine()
    config = SearchConfig(
        max_depth=2,
        time_limit_ms=None,
        max_nodes=None,
        transposition_table_mb=4,
        quiescence=False,
        quiescence_max_depth=0,
        policy_ordering=False,
        aspiration_window_cp=0,
        full_root_scores=True,
    )
    engine.search(game, config)
    second = engine.search(game, config)
    assert second.tt_hits > 0, second.tt_hits
    assert game.fen() == START_FEN and not game.moves and not game.undo_stack
    engine.clear()
    print(f"持久置换表 OK：second tt_hits={second.tt_hits}")


def _check_aspiration() -> None:
    game = GameState(START_FEN)
    engine = SearchEngine()
    config = SearchConfig(
        max_depth=3,
        time_limit_ms=2000,
        max_nodes=None,
        transposition_table_mb=4,
        quiescence=False,
        quiescence_max_depth=0,
        policy_ordering=False,
        aspiration_min_depth=2,
    )
    progress = []
    result = engine.search(game, config, on_iteration=progress.append)
    assert result.best_move is not None
    assert result.depth >= 2
    assert progress and progress[-1].depth == result.depth
    assert progress[-1].pv and progress[-1].pv[0] == result.best_move
    assert game.fen() == START_FEN and not game.moves and not game.undo_stack
    print(
        f"窄窗口 OK：depth={result.depth} nodes={result.nodes} "
        f"score={result.score} pv={len(progress[-1].pv)}"
    )


def _check_nn_value() -> None:
    if not CHECKPOINT.is_file():
        print("NN 叶子评估跳过：best checkpoint 不存在")
        return
    from chuxiaojiang.network.evaluator import TorchEvaluator

    evaluator = TorchEvaluator(CHECKPOINT, device="cpu")
    engine = SearchEngine(evaluator)
    game = GameState(START_FEN)
    config = SearchConfig(
        max_depth=1,
        time_limit_ms=None,
        max_nodes=200,
        transposition_table_mb=4,
        quiescence=False,
        quiescence_max_depth=0,
        policy_ordering=False,
        evaluation_backend="network",
        full_root_scores=True,
    )
    result = engine.search(game, config)
    assert result.best_move is not None
    assert game.fen() == START_FEN and not game.moves and not game.undo_stack
    print(f"NN 叶子评估 OK：best={result.best_move.iccs()} score={result.score}")


def _check_nn_ordering() -> None:
    if not CHECKPOINT.is_file():
        print("NN 排序跳过：best checkpoint 不存在")
        return
    from chuxiaojiang.network.evaluator import TorchEvaluator

    evaluator = TorchEvaluator(CHECKPOINT, device="cpu")
    feature_codec = FeatureCodec()
    action_codec = ActionCodec()
    game = GameState(START_FEN)
    legal = game.legal_moves()
    actions = [action_codec.encode(move) for move in legal]
    policy, value = evaluator.evaluate(feature_codec.encode(game), actions)
    assert policy.shape == (len(legal),)
    assert abs(float(policy.sum()) - 1.0) < 1e-4
    assert -1.0 <= value <= 1.0
    engine = SearchEngine(evaluator)
    config = SearchConfig(
        max_depth=1,
        time_limit_ms=None,
        max_nodes=2000,
        transposition_table_mb=4,
        quiescence=False,
        quiescence_max_depth=0,
        policy_ordering=True,
    )
    result = engine.search(game, config)
    assert result.best_move is not None
    assert game.fen() == START_FEN and not game.moves and not game.undo_stack
    print(f"NN 排序 OK：best={result.best_move.iccs()} value={value:.3f}")


def main() -> None:
    _check_evaluation()
    _check_tt()
    _check_config()
    _check_persistent_tt()
    _check_perpetual_check()
    _check_mate()
    _check_clock()
    _check_node_cap()
    _check_aspiration()
    _check_nn_value()
    _check_nn_ordering()
    print("Search PASS")


if __name__ == "__main__":
    main()
