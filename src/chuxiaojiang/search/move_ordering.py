"""着法排序：TT → 吃子 → 将军 → NN Policy → Killer → History。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.geometry import (
    HORSE_CHECK_SOURCES,
    HORSE_LEG_SQUARES,
    KING_LINE_SQUARES,
    PAWN_ATTACK_SOURCES,
)
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import BLACK_KING, RED_HORSE, RED_KING, RED_PAWN
from chuxiaojiang.core.rule_validator import is_in_check

_TT_SCORE = 1 << 60
_CAPTURE_SCORE = 1 << 50
_CHECK_SCORE = 1 << 40
_POLICY_SCORE = 1 << 30
_KILLER_SCORE = 1 << 20


class MoveOrderer:
    """维护 killer/history 的着法排序器。"""

    def __init__(self) -> None:
        self.history: dict[Move, int] = defaultdict(int)
        self.killers: dict[int, list[Move]] = {}

    def order(
        self,
        moves: Sequence[Move],
        board: BoardState,
        *,
        tt_move: Move | None = None,
        policy_scores: Mapping[Move, float] | None = None,
        ply: int = 0,
    ) -> list[Move]:
        """返回从高到低排序的着法；不修改入参。"""
        killers = self.killers.get(ply, ())
        squares = board.squares
        side = board.side_to_move
        enemy_king_piece = BLACK_KING if side > 0 else RED_KING
        try:
            enemy_king_square = squares.index(enemy_king_piece)
        except ValueError:
            enemy_king_square = -1
        scores: list[tuple[int, Move]] = []
        for move in moves:
            score = 0
            if move == tt_move:
                score = _TT_SCORE
            else:
                captured = squares[move.to_sq]
                if captured != 0:
                    attacker = abs(squares[move.from_sq])
                    score = _CAPTURE_SCORE + abs(captured) * 10 - attacker
                elif self._gives_check(board, move, side, enemy_king_square):
                    score = _CHECK_SCORE
                elif policy_scores is not None and move in policy_scores:
                    score = _POLICY_SCORE + int(policy_scores[move] * 1000)
                elif move in killers:
                    score = _KILLER_SCORE
            score += self.history[move]
            scores.append((score, move))
        scores.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scores]

    def record_cutoff(self, move: Move, ply: int, depth: int = 1) -> None:
        """记录 beta 截断着法，更新 killer 与 history。"""
        bucket = self.killers.setdefault(ply, [])
        if move in bucket:
            bucket.remove(move)
        bucket.insert(0, move)
        del bucket[2:]
        self.history[move] += depth * depth

    def _gives_check(
        self,
        board: BoardState,
        move: Move,
        side: int,
        enemy_king_square: int,
    ) -> bool:
        """判断走子后是否将军；先用几何条件排除不可能将军的着法。"""
        if enemy_king_square >= 0 and not _could_give_check(
            board, move, side, enemy_king_square
        ):
            return False
        undo = board.make_move_unchecked(move)
        try:
            return is_in_check(board)
        finally:
            board.unmake_move_unchecked(move, undo)


def _could_give_check(
    board: BoardState,
    move: Move,
    side: int,
    king_square: int,
) -> bool:
    """给出“该着法可能将军”的必要条件，用于跳过昂贵的全盘扫描。

    将军只可能来自：

    - 起点在目标帅/将同行/同列：移开挡子形成车/炮/将帅照面；
    - 起点在目标帅/将的马腿格：移开挡马腿的棋子；
    - 终点在目标帅/将同行/同列：车/炮/帅将直接攻击，或落子成为己方炮架；
    - 马跳到能攻击目标帅/将的马位；
    - 兵/卒走到能攻击目标帅/将的位置。
    """
    squares = board.squares
    line = KING_LINE_SQUARES[king_square]
    if move.from_sq in line or move.from_sq in HORSE_LEG_SQUARES[king_square]:
        return True
    if move.to_sq in line:
        return True
    piece = squares[move.from_sq]
    piece_type = piece if piece > 0 else -piece
    if piece_type == RED_HORSE:
        return move.to_sq in HORSE_CHECK_SOURCES[king_square]
    if piece_type == RED_PAWN:
        return move.to_sq in PAWN_ATTACK_SOURCES[side][king_square]
    return False
