"""着法排序：TT → 吃子 → 将军 → NN Policy → Killer → History。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.move import Move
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
        scores: list[tuple[int, Move]] = []
        for move in moves:
            score = 0
            if move == tt_move:
                score = _TT_SCORE
            else:
                captured = board.piece_at(move.to_sq)
                if captured != 0:
                    attacker = abs(board.piece_at(move.from_sq))
                    score = _CAPTURE_SCORE + abs(captured) * 10 - attacker
                elif self._gives_check(board, move):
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

    def _gives_check(self, board: BoardState, move: Move) -> bool:
        """模拟走子后判断是否将军，并在 finally 中严格回退。"""
        undo = board.make_move_unchecked(move)
        try:
            return is_in_check(board)
        finally:
            board.unmake_move_unchecked(move, undo)
