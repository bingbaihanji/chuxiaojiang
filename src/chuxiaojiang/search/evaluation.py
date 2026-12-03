"""手工局面评估：子力 + 位置分，统一当前走子方视角（厘兵分）。"""

from __future__ import annotations

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.piece import (
    RED,
    RED_ADVISOR,
    RED_CANNON,
    RED_ELEPHANT,
    RED_HORSE,
    RED_KING,
    RED_PAWN,
    RED_ROOK,
    piece_type,
)
from chuxiaojiang.notation.iccs import BOARD_SIZE, square_file, square_rank

PIECE_VALUES: dict[int, int] = {
    RED_KING: 6000,
    RED_ROOK: 900,
    RED_CANNON: 450,
    RED_HORSE: 450,
    RED_ADVISOR: 200,
    RED_ELEPHANT: 200,
    RED_PAWN: 100,
}


_DEVELOPMENT_PENALTY = 15
_KING_HOME_BONUS = 15
_HOME_FILES = {
    RED_ROOK: (0, 8),
    RED_HORSE: (1, 7),
    RED_CANNON: (1, 7),
}


def _position_bonus(piece: int, square: int) -> int:
    """返回棋子自身视角的位置加分（红为正、黑同值）。"""
    piece_type_id = piece_type(piece)
    file = square_file(square)
    rank = square_rank(square)
    progress = rank if piece > 0 else 9 - rank
    own_back = 0 if piece > 0 else 9
    if piece_type_id == RED_KING:
        return _KING_HOME_BONUS if file == 4 and rank == own_back else 0
    if piece_type_id in _HOME_FILES:
        if piece_type_id == RED_CANNON:
            home_rank = 2 if piece > 0 else 7
        else:
            home_rank = own_back
        if rank == home_rank and file in _HOME_FILES[piece_type_id]:
            return -_DEVELOPMENT_PENALTY
    if piece_type_id == RED_PAWN:
        bonus = 50 if progress >= 5 else 0
        return bonus + (10 if 3 <= file <= 5 else 0)
    if piece_type_id == RED_HORSE:
        distance = abs(file - 4) + abs(rank - 4.5)
        return max(0, 20 - int(3 * distance))
    if piece_type_id == RED_CANNON:
        return 10 if 3 <= file <= 5 else 0
    if piece_type_id == RED_ROOK:
        return 5 if 3 <= file <= 5 else 0
    return 0


def _build_piece_square_table() -> tuple[tuple[int, ...], ...]:
    """按棋子编码预计算“子力 + 位置”分值，避免评估热路径重复计算。"""
    table: list[tuple[int, ...]] = [()] * 15
    table[7] = (0,) * BOARD_SIZE  # 空棋子占位，评估时不会读取
    for piece in range(-7, 8):
        if piece == 0:
            continue
        sign = 1 if piece > 0 else -1
        value = PIECE_VALUES[abs(piece)]
        table[piece + 7] = tuple(
            sign * (value + _position_bonus(piece, square))
            for square in range(BOARD_SIZE)
        )
    return tuple(table)


_PIECE_SQUARE = _build_piece_square_table()


def evaluate(board: BoardState) -> int:
    """当前走子方视角评估；红方为正，黑方为负。"""
    squares = board.squares
    table = _PIECE_SQUARE
    total = 0
    for square in range(BOARD_SIZE):
        piece = squares[square]
        if piece != 0:
            total += table[piece + 7][square]
    return total if board.side_to_move == RED else -total


def evaluate_game(game: GameState) -> int:
    """搜索叶子评估的统一签名：手工评估只依赖棋盘状态。"""
    return evaluate(game.board)
