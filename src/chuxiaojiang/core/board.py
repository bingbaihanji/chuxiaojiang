"""棋盘状态与无校验增量走子原语。

棋盘为一维 90 格整数数组，下标约定见 ``chuxiaojiang.notation.iccs``
（``index = rank * 9 + file``）。``BoardState`` 只负责状态容器与
Make/Unmake 原语，不做合法性校验：调用方必须先保证走法在规则上合法，
且起点格存在己方棋子。
"""

from dataclasses import dataclass

from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import BLACK, EMPTY, RED
from chuxiaojiang.core.zobrist import SIDE_KEY, ZOBRIST, compute_key
from chuxiaojiang.notation.iccs import BOARD_SIZE


@dataclass(slots=True)
class UndoState:
    """一次 ``make_move_unchecked`` 之前的完整快照，供严格逆操作恢复。"""

    moved_piece: int
    captured_piece: int
    prev_side: int
    prev_zobrist: int
    prev_halfmove: int
    prev_fullmove: int


@dataclass(slots=True)
class BoardState:
    """中国象棋棋盘状态：棋子摆放、走子方、计步与 Zobrist 键。"""

    squares: list[int]
    side_to_move: int
    halfmove_clock: int = 0
    fullmove_number: int = 1
    zobrist_key: int = 0

    def __post_init__(self) -> None:
        if len(self.squares) != BOARD_SIZE:
            raise ValueError(f"棋盘数组长度必须为 {BOARD_SIZE}，实际为 {len(self.squares)}")
        if self.side_to_move not in (RED, BLACK):
            raise ValueError(f"非法走子方编码: {self.side_to_move}")

    def _check_square(self, square: int) -> None:
        if not 0 <= square < BOARD_SIZE:
            raise ValueError(f"格子索引越界: {square!r}（有效范围 0..{BOARD_SIZE - 1}）")

    def piece_at(self, square: int) -> int:
        """返回指定格子上的棋子编码，空格为 0。"""
        self._check_square(square)
        return self.squares[square]

    def set_piece(self, square: int, piece: int) -> None:
        """直接设置格子内容（不更新 Zobrist）。

        批量摆子结束后必须调用 ``recompute_zobrist`` 重建局面键。
        """
        self._check_square(square)
        self.squares[square] = piece

    def recompute_zobrist(self) -> None:
        """按当前棋子摆放与走子方重新计算 Zobrist 键。"""
        self.zobrist_key = compute_key(self.squares, self.side_to_move)

    def make_move_unchecked(self, move: Move) -> UndoState:
        """执行走法（不校验合法性），返回可用于严格逆操作的快照。"""
        moved = self.squares[move.from_sq]
        captured = self.squares[move.to_sq]
        undo = UndoState(
            moved_piece=moved,
            captured_piece=captured,
            prev_side=self.side_to_move,
            prev_zobrist=self.zobrist_key,
            prev_halfmove=self.halfmove_clock,
            prev_fullmove=self.fullmove_number,
        )
        self.squares[move.to_sq] = moved
        self.squares[move.from_sq] = EMPTY
        key = self.zobrist_key ^ ZOBRIST[(moved, move.from_sq)] ^ ZOBRIST[(moved, move.to_sq)]
        if captured != EMPTY:
            key ^= ZOBRIST[(captured, move.to_sq)]
        self.zobrist_key = key ^ SIDE_KEY
        self.halfmove_clock = 0 if captured else self.halfmove_clock + 1
        if self.side_to_move == BLACK:
            self.fullmove_number += 1
        self.side_to_move = -self.side_to_move
        return undo

    def unmake_move_unchecked(self, move: Move, undo: UndoState) -> None:
        """严格撤销一次 ``make_move_unchecked``，恢复棋子、走子方、计步与 Zobrist 键。"""
        self.squares[move.from_sq] = undo.moved_piece
        self.squares[move.to_sq] = undo.captured_piece
        self.side_to_move = undo.prev_side
        self.halfmove_clock = undo.prev_halfmove
        self.fullmove_number = undo.prev_fullmove
        self.zobrist_key = undo.prev_zobrist
