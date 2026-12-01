"""被将军扫描：判断帅/将所在格是否被指定一方攻击。

本模块只实现能够攻击到对方帅/将的兵种：车、炮（隔炮架）、将帅照面（fly king）、
马（含马腿）、兵/卒（含过河后的横向攻击）。士/仕与相/象受九宫、河界限制，
几何上不可能攻击到对方帅/将，故不参与扫描。
"""

from chuxiaojiang.core.board import BoardState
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
from chuxiaojiang.notation.iccs import (
    BOARD_FILES,
    BOARD_RANKS,
    BOARD_SIZE,
    square_file,
    square_index,
    square_rank,
)

# 横竖四方向：(文件增量, 行增量)
_ORTHOGONAL_STEPS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
# 马的 8 个日字位移（从马位指向目标格）
_HORSE_STEPS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (2, 1),
    (-1, 2),
    (-2, 1),
    (1, -2),
    (2, -1),
    (-1, -2),
    (-2, -1),
)

_ROOK_BY_SIDE = {RED: RED_ROOK, BLACK: BLACK_ROOK}
_CANNON_BY_SIDE = {RED: RED_CANNON, BLACK: BLACK_CANNON}
_KING_BY_SIDE = {RED: RED_KING, BLACK: BLACK_KING}
_HORSE_BY_SIDE = {RED: RED_HORSE, BLACK: BLACK_HORSE}
_PAWN_BY_SIDE = {RED: RED_PAWN, BLACK: BLACK_PAWN}


def _in_board(file: int, rank: int) -> bool:
    """文件/行是否落在 9×10 棋盘内。"""
    return 0 <= file < BOARD_FILES and 0 <= rank < BOARD_RANKS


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

    target_file = square_file(square)
    target_rank = square_rank(square)
    squares = board.squares

    rook = _ROOK_BY_SIDE[by_side]
    cannon = _CANNON_BY_SIDE[by_side]
    king = _KING_BY_SIDE[by_side]

    # 车 / 炮 / 将帅照面：沿横竖四方向扫描
    for step_file, step_rank in _ORTHOGONAL_STEPS:
        file = target_file + step_file
        rank = target_rank + step_rank
        screen_seen = False
        while _in_board(file, rank):
            piece = squares[square_index(file, rank)]
            if piece != EMPTY:
                if not screen_seen:
                    # 第一个棋子直接挡路：车可攻击；仅纵向存在将帅照面
                    if piece == rook or (step_file == 0 and piece == king):
                        return True
                    # 任意棋子都可作为炮架，继续越过它扫描
                    screen_seen = True
                else:
                    # 炮架之后的第二个棋子：己方炮可隔子攻击，随后停止
                    if piece == cannon:
                        return True
                    break
            file += step_file
            rank += step_rank

    # 马：反向枚举马位，并校验马腿（马位沿 2 格方向相邻的格）为空
    horse = _HORSE_BY_SIDE[by_side]
    for step_file, step_rank in _HORSE_STEPS:
        horse_file = target_file - step_file
        horse_rank = target_rank - step_rank
        if not _in_board(horse_file, horse_rank):
            continue
        if squares[square_index(horse_file, horse_rank)] != horse:
            continue
        if abs(step_file) == 2:
            leg_file, leg_rank = horse_file + step_file // 2, horse_rank
        else:
            leg_file, leg_rank = horse_file, horse_rank + step_rank // 2
        if squares[square_index(leg_file, leg_rank)] == EMPTY:
            return True

    # 兵/卒：前向来源（红兵上行、黑卒下行）与过河后的横向来源
    pawn = _PAWN_BY_SIDE[by_side]
    forward_source_rank = target_rank - 1 if by_side == RED else target_rank + 1
    if _in_board(target_file, forward_source_rank):
        if squares[square_index(target_file, forward_source_rank)] == pawn:
            return True
    # 横向攻击的来源行与目标行相同：红兵过河后 rank >= 5，黑卒过河后 rank <= 4
    crossed = target_rank >= 5 if by_side == RED else target_rank <= 4
    if crossed:
        for file_delta in (-1, 1):
            file = target_file + file_delta
            if _in_board(file, target_rank):
                if squares[square_index(file, target_rank)] == pawn:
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
