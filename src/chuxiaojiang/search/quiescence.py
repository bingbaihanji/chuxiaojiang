"""静态搜索：非将军时只扩展吃子；被将军时搜索全部应对。"""

from __future__ import annotations

from collections.abc import Callable

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.search.constants import INF, MATE_SCORE
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.time_manager import TimeManager

Evaluate = Callable[[BoardState], int]


def quiescence(
    game: GameState,
    alpha: int,
    beta: int,
    *,
    evaluate: Evaluate,
    orderer: MoveOrderer,
    time_manager: TimeManager,
    ply: int,
    max_depth: int,
) -> int:
    """返回当前走子方视角分值；时间/节点超限抛 SearchAbort。"""
    time_manager.tick()
    in_check = is_in_check(game.board)
    legal = game.legal_moves()
    if not legal:
        return -MATE_SCORE + ply
    if max_depth <= 0:
        return evaluate(game.board)
    stand = evaluate(game.board) if not in_check else -INF
    if not in_check:
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
    moves = legal if in_check else [
        move for move in legal if game.board.piece_at(move.to_sq) != 0
    ]
    if not moves:
        return stand
    ordered = orderer.order(moves, game.board, ply=ply)
    best = stand if not in_check else -INF
    for move in ordered:
        game.make_move(move)
        try:
            score = -quiescence(
                game,
                -beta,
                -alpha,
                evaluate=evaluate,
                orderer=orderer,
                time_manager=time_manager,
                ply=ply + 1,
                max_depth=max_depth - 1,
            )
        finally:
            game.unmake_move()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            orderer.record_cutoff(move, ply)
            break
    return best
