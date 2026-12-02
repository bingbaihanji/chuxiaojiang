"""根节点 Alpha-Beta 搜索。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.search.constants import INF, MATE_SCORE
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.negamax import negamax
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.time_manager import TimeManager
from chuxiaojiang.search.transposition_table import TranspositionTable, TTFlag


@dataclass(frozen=True)
class RootResult:
    """根搜索的最终分值与此层最佳着法。"""

    score: int
    best_move: Move | None


def search_root(
    game: GameState,
    depth: int,
    *,
    evaluate: Callable[[BoardState], int],
    orderer: MoveOrderer,
    tt: TranspositionTable,
    time_manager: TimeManager,
    config: SearchConfig,
    policy_scores: Mapping[Move, float] | None = None,
) -> RootResult:
    """完成一个深度的根搜索；超时抛 SearchAbort（局面已完整回退）。"""
    time_manager.tick()
    legal = game.legal_moves()
    if not legal:
        return RootResult(-MATE_SCORE, None)
    key = game.board.zobrist_key
    entry = tt.probe(key)
    tt_move = entry.best_move if entry is not None else None
    ordered = orderer.order(
        legal, game.board, tt_move=tt_move, policy_scores=policy_scores, ply=0
    )
    alpha = -INF
    beta = INF
    best = -INF
    best_move = None
    for move in ordered:
        time_manager.tick()
        game.make_move(move)
        try:
            score = -negamax(
                game,
                depth - 1,
                -beta,
                -alpha,
                evaluate=evaluate,
                orderer=orderer,
                tt=tt,
                time_manager=time_manager,
                config=config,
                ply=1,
            )
        finally:
            game.unmake_move()
        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            orderer.record_cutoff(move, 0, depth)
            break
    tt.store(key, depth, best, TTFlag.EXACT, best_move)
    return RootResult(best, best_move)
