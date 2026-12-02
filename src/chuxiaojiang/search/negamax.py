"""递归 Negamax + Alpha-Beta 核心。

非首个着法先用零窗口试探，只有得分落入 (alpha, beta) 才用完整窗口重搜，
即 PVS（Principal Variation Search）。零窗口试探的分值只是边界，不能作为
精确根节点分值使用。
"""

from __future__ import annotations

from collections.abc import Callable

from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.repetition import (
    VERDICT_DRAW,
    VERDICT_PERPETUAL_CHECK_LOSS,
    classify_repetition,
)
from chuxiaojiang.search.constants import INF, MATE_SCORE
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.quiescence import quiescence
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.time_manager import TimeManager
from chuxiaojiang.search.transposition_table import (
    TranspositionTable,
    TTFlag,
    score_from_tt,
    score_to_tt,
)

Evaluate = Callable[[GameState], int]


def negamax(
    game: GameState,
    depth: int,
    alpha: int,
    beta: int,
    *,
    evaluate: Evaluate,
    orderer: MoveOrderer,
    tt: TranspositionTable,
    time_manager: TimeManager,
    config: SearchConfig,
    ply: int = 0,
) -> int:
    """返回当前走子方视角分值；超时抛 SearchAbort，且已回退所有走子。"""
    time_manager.tick()
    verdict = classify_repetition(
        game.keys, game.check_flags, game.mover_sides, game.board.zobrist_key
    )
    if verdict.kind == VERDICT_DRAW:
        return 0
    if verdict.kind == VERDICT_PERPETUAL_CHECK_LOSS:
        losing = verdict.losing_side == game.board.side_to_move
        return (-MATE_SCORE + ply) if losing else (MATE_SCORE - ply)

    if depth <= 0:
        if config.quiescence:
            return quiescence(
                game,
                alpha,
                beta,
                evaluate=evaluate,
                orderer=orderer,
                time_manager=time_manager,
                ply=ply,
                max_depth=config.quiescence_max_depth,
            )
        legal = game.legal_moves()
        return evaluate(game) if legal else -MATE_SCORE + ply

    key = game.board.zobrist_key
    entry = tt.probe(key)
    tt_move = entry.best_move if entry is not None else None
    if entry is not None and entry.depth >= depth:
        entry_score = score_from_tt(entry.score, ply)
        if entry.flag == TTFlag.EXACT:
            return entry_score
        if entry.flag == TTFlag.LOWER and entry_score >= beta:
            return entry_score
        if entry.flag == TTFlag.UPPER and entry_score <= alpha:
            return entry_score

    legal = game.legal_moves()
    if not legal:
        return -MATE_SCORE + ply
    ordered = orderer.order(legal, game.board, tt_move=tt_move, ply=ply)
    alpha_orig = alpha
    best = -INF
    best_move = None
    for index, move in enumerate(ordered):
        game.make_move(move)
        try:
            if index == 0:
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
                    ply=ply + 1,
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
                    ply=ply + 1,
                )
                if alpha < score < beta:
                    # 零窗口试探落入窗口内，必须用完整窗口确认精确值。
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
                        ply=ply + 1,
                    )
        finally:
            game.unmake_move()
        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            orderer.record_cutoff(move, ply, depth)
            break

    if best <= alpha_orig:
        flag = TTFlag.UPPER
    elif best >= beta:
        flag = TTFlag.LOWER
    else:
        flag = TTFlag.EXACT
    tt.store(key, depth, score_to_tt(best, ply), flag, best_move)
    return best
