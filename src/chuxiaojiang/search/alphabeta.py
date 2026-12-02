"""根节点 Alpha-Beta 搜索（PVS + 可选窄窗口）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.search.constants import INF, MATE_SCORE
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.negamax import negamax
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.time_manager import TimeManager
from chuxiaojiang.search.transposition_table import TranspositionTable, TTFlag

Evaluate = Callable[[GameState], int]


@dataclass(frozen=True)
class RootResult:
    """根搜索的最终分值、此层最佳着法与各根着法分值。

    ``move_scores`` 按根节点实际搜索顺序记录 ``(着法, 分值)``；由于 PVS
    对非首个着法先做零窗口试探，非最佳着法的分值可能只是上界，不能当作
    精确值使用。需要完整根分值时应关闭窄窗口与 PVS 截断（``full_root_scores``）。
    """

    score: int
    best_move: Move | None
    move_scores: tuple[tuple[Move, int], ...] = ()


def search_root(
    game: GameState,
    depth: int,
    *,
    evaluate: Evaluate,
    orderer: MoveOrderer,
    tt: TranspositionTable,
    time_manager: TimeManager,
    config: SearchConfig,
    policy_scores: Mapping[Move, float] | None = None,
    alpha: int = -INF,
    beta: int = INF,
    pvs: bool = True,
    root_moves: Sequence[Move] | None = None,
) -> RootResult:
    """完成一个深度的根搜索；超时抛 SearchAbort（局面已完整回退）。"""
    time_manager.tick()
    legal = list(root_moves) if root_moves is not None else game.legal_moves()
    if not legal:
        return RootResult(-MATE_SCORE, None)
    key = game.board.zobrist_key
    entry = tt.probe(key)
    tt_move = entry.best_move if entry is not None else None
    ordered = orderer.order(
        legal, game.board, tt_move=tt_move, policy_scores=policy_scores, ply=0
    )
    alpha_orig = alpha
    beta_orig = beta
    best = -INF
    best_move = None
    move_scores: list[tuple[Move, int]] = []
    for index, move in enumerate(ordered):
        time_manager.tick()
        game.make_move(move)
        try:
            if index == 0 or not pvs:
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
            else:
                score = -negamax(
                    game,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    evaluate=evaluate,
                    orderer=orderer,
                    tt=tt,
                    time_manager=time_manager,
                    config=config,
                    ply=1,
                )
                if alpha < score < beta:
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
        move_scores.append((move, score))
        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            orderer.record_cutoff(move, 0, depth)
            break
    if best <= alpha_orig:
        flag = TTFlag.UPPER
    elif best >= beta_orig:
        flag = TTFlag.LOWER
    else:
        flag = TTFlag.EXACT
    tt.store(key, depth, best, flag, best_move)
    return RootResult(best, best_move, tuple(move_scores))
