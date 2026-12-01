"""棋子编码、颜色/类型工具与 FEN 字符映射。

编码约定：空为 0；红方 +1..+7，黑方 -1..-7，绝对值表示兵种。
"""

EMPTY = 0

RED = 1
BLACK = -1

RED_KING = 1
RED_ADVISOR = 2
RED_ELEPHANT = 3
RED_HORSE = 4
RED_ROOK = 5
RED_CANNON = 6
RED_PAWN = 7

BLACK_KING = -1
BLACK_ADVISOR = -2
BLACK_ELEPHANT = -3
BLACK_HORSE = -4
BLACK_ROOK = -5
BLACK_CANNON = -6
BLACK_PAWN = -7

PIECE_TO_FEN: dict[int, str] = {
    RED_KING: "K",
    RED_ADVISOR: "A",
    RED_ELEPHANT: "B",
    RED_HORSE: "N",
    RED_ROOK: "R",
    RED_CANNON: "C",
    RED_PAWN: "P",
}

# 大写映射红方，小写映射黑方。
FEN_TO_PIECE: dict[str, int] = {
    **{fen: piece for piece, fen in PIECE_TO_FEN.items()},
    **{fen.lower(): -piece for piece, fen in PIECE_TO_FEN.items()},
}


def piece_color(piece: int) -> int:
    """返回棋子颜色：0 为空，+1 红方，−1 黑方。"""
    if piece == EMPTY:
        return 0
    return RED if piece > 0 else BLACK


def piece_type(piece: int) -> int:
    """返回棋子兵种（编码绝对值），空为 0。"""
    return abs(piece)


def is_color(piece: int, side: int) -> bool:
    """判断棋子是否属于指定颜色（空棋子永不属于任何一方）。"""
    return piece != EMPTY and piece_color(piece) == side
