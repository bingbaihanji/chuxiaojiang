"""确定性 Zobrist 表与局面键计算。

键由 blake2b 从固定标签派生，不依赖随机数状态，跨版本、跨平台稳定。
"""

import hashlib

from chuxiaojiang.core.piece import (
    BLACK,
    BLACK_ADVISOR,
    BLACK_CANNON,
    BLACK_ELEPHANT,
    BLACK_HORSE,
    BLACK_KING,
    BLACK_PAWN,
    BLACK_ROOK,
    RED_ADVISOR,
    RED_CANNON,
    RED_ELEPHANT,
    RED_HORSE,
    RED_KING,
    RED_PAWN,
    RED_ROOK,
)
from chuxiaojiang.notation.iccs import BOARD_SIZE

_PIECES = (
    RED_KING,
    RED_ADVISOR,
    RED_ELEPHANT,
    RED_HORSE,
    RED_ROOK,
    RED_CANNON,
    RED_PAWN,
    BLACK_KING,
    BLACK_ADVISOR,
    BLACK_ELEPHANT,
    BLACK_HORSE,
    BLACK_ROOK,
    BLACK_CANNON,
    BLACK_PAWN,
)


def _hash64(label: str) -> int:
    """从 UTF-8 标签派生 64 位无符号整数。"""
    digest = hashlib.blake2b(label.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


# 模块导入时预生成 14 × 90 = 1260 个棋子-格子键。
ZOBRIST: dict[tuple[int, int], int] = {
    (piece, square): _hash64(f"chuxiaojiang-zobrist:piece:{piece}:{square}")
    for piece in _PIECES
    for square in range(BOARD_SIZE)
}

SIDE_KEY = _hash64("chuxiaojiang-zobrist:side")


def compute_key(squares: list[int] | tuple[int, ...], side_to_move: int) -> int:
    """计算局面 Zobrist 键：空棋盘为 0，各棋子异或，黑方走子再异或 ``SIDE_KEY``。"""
    if len(squares) != BOARD_SIZE:
        raise ValueError(f"棋盘长度非法: {len(squares)}（须为 {BOARD_SIZE}）")
    key = 0
    for square, piece in enumerate(squares):
        if piece:
            key ^= ZOBRIST[(piece, square)]
    if side_to_move == BLACK:
        key ^= SIDE_KEY
    return key
