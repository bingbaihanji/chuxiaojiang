"""被将军扫描：判断帅/将所在格是否被指定一方攻击。

本模块只实现能够攻击到对方帅/将的兵种：车、炮（隔炮架）、将帅照面（fly king）、
马（含马腿）、兵/卒（含过河后的横向攻击）。士/仕与相/象受九宫、河界限制，
几何上不可能攻击到对方帅/将，故不参与扫描。
"""

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.geometry import (
    HORSE_ATTACKERS,
    ORTHOGONAL_RAYS,
    PAWN_ATTACK_SOURCES,
)
from chuxiaojiang.core.piece import (
    BLACK,
    BLACK_CANNON,
    BLACK_HORSE,
    BLACK_KING,
    BLACK_PAWN,
    BLACK_ROOK,
    EMPTY,
    RED,
    RED_CANNON,
    RED_HORSE,
    RED_KING,
    RED_PAWN,
    RED_ROOK,
)
from chuxiaojiang.notation.iccs import BOARD_FILES, BOARD_SIZE

_ROOK_BY_SIDE = {RED: RED_ROOK, BLACK: BLACK_ROOK}
_CANNON_BY_SIDE = {RED: RED_CANNON, BLACK: BLACK_CANNON}
_KING_BY_SIDE = {RED: RED_KING, BLACK: BLACK_KING}
_HORSE_BY_SIDE = {RED: RED_HORSE, BLACK: BLACK_HORSE}
_PAWN_BY_SIDE = {RED: RED_PAWN, BLACK: BLACK_PAWN}


def _validate_side(side: int) -> None:
    """校验阵营取值。"""
    if side not in (RED, BLACK):
        raise ValueError(f"非法阵营: {side}（应为 +1 红 / -1 黑）")


def is_square_attacked(board: BoardState, square: int, by_side: int) -> bool:
    """目标格是否被 ``by_side`` 一方攻击。

    该函数仅用于判断帅/将是否被将军，因此只扫描能攻击到帅/将的兵种：

    - 车：沿横竖四方向遇到的第一个棋子为己方车；
    - 炮：沿横竖四方向遇到的第一个棋子为炮架（任意颜色、任意兵种），
      炮架之后的第二个棋子为己方炮；
    - 将帅照面：沿同一文件（纵向）遇到的第一个棋子为己方帅/将；
    - 马：反向枚举 8 个马位，且马腿格必须为空；
    - 兵/卒：反向检查前向来源与过河后的横向来源。

    Args:
        board: 当前局面。
        square: 目标格一维索引（调用方传入帅/将所在格）。
        by_side: 攻击方（+1 红 / -1 黑）。

    Returns:
        目标格是否被 by_side 攻击。

    Raises:
        ValueError: 目标格索引越界，或攻击方阵营非法。
    """
    if not 0 <= square < BOARD_SIZE:
        raise ValueError(
            f"目标格索引越界: {square!r}（有效范围 0..{BOARD_SIZE - 1}）"
        )
    _validate_side(by_side)

    squares = board.squares
    rook = _ROOK_BY_SIDE[by_side]
    cannon = _CANNON_BY_SIDE[by_side]
    king = _KING_BY_SIDE[by_side]

    # 车 / 炮 / 将帅照面：沿预计算射线扫描
    for ray in ORTHOGONAL_RAYS[square]:
        length = len(ray)
        index = 0
        while index < length and squares[ray[index]] == EMPTY:
            index += 1
        if index >= length:
            continue
        first_square = ray[index]
        first_piece = squares[first_square]
        if first_piece == rook:
            return True
        # 将帅照面只在同一文件（纵向）成立
        if first_piece == king and first_square % BOARD_FILES == square % BOARD_FILES:
            return True
        # 第一个非空格是炮架，越过它检查第二个非空格是否为炮
        index += 1
        while index < length and squares[ray[index]] == EMPTY:
            index += 1
        if index < length and squares[ray[index]] == cannon:
            return True

    # 马：反向索引马位，并校验马腿为空
    horse = _HORSE_BY_SIDE[by_side]
    for horse_square, leg_square in HORSE_ATTACKERS[square]:
        if squares[horse_square] == horse and squares[leg_square] == EMPTY:
            return True

    # 兵/卒：反向索引可攻击该格的位置
    pawn = _PAWN_BY_SIDE[by_side]
    for pawn_square in PAWN_ATTACK_SOURCES[by_side][square]:
        if squares[pawn_square] == pawn:
            return True

    return False


def is_in_check(board: BoardState, side: int | None = None) -> bool:
    """判断指定一方是否被将军。

    Args:
        board: 当前局面。
        side: 被检查的一方；默认取 ``board.side_to_move``。
            显式传入用于模拟走子后的校验（此时 ``board.side_to_move`` 已翻转为对方）。

    Returns:
        该方帅/将是否正被对方攻击。

    Raises:
        ValueError: 阵营非法，或局面中缺少该方帅/将。
    """
    side_to_check = board.side_to_move if side is None else side
    _validate_side(side_to_check)

    king_piece = _KING_BY_SIDE[side_to_check]
    try:
        king_square = board.squares.index(king_piece)
    except ValueError as exc:
        side_name = "红" if side_to_check == RED else "黑"
        raise ValueError(f"局面缺少{side_name}方帅/将，无法判定将军") from exc

    return is_square_attacked(board, king_square, -side_to_check)
