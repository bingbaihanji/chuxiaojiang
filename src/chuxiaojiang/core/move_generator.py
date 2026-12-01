"""伪合法着法生成与合法过滤。

生成规则覆盖帅/将（九宫内直行一步）、仕/士（九宫内斜行一步）、相/象（田字、
塞象眼、不过河）、马（日字、蹩马腿）、车（横竖滑行）、炮（平移与隔炮架吃子）、
兵/卒（前进一步与过河后的横向一步）。合法过滤采用“模拟走子后扫描走子方是否
被将军”的方式，同时覆盖将帅照面规则。
"""

from collections.abc import Callable

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import (
    BLACK,
    EMPTY,
    RED,
    RED_ADVISOR,
    RED_CANNON,
    RED_ELEPHANT,
    RED_HORSE,
    RED_KING,
    RED_PAWN,
    RED_ROOK,
    piece_color,
    piece_type,
)
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.notation.iccs import (
    BOARD_FILES,
    BOARD_RANKS,
    square_file,
    square_index,
    square_rank,
)

# 横竖四方向：(文件增量, 行增量)
_ORTHOGONAL_STEPS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
# 斜向四方向：(文件增量, 行增量)
_DIAGONAL_STEPS: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))
# 马的 8 个日字位移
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


def _in_board(file: int, rank: int) -> bool:
    """文件/行是否落在 9×10 棋盘内。"""
    return 0 <= file < BOARD_FILES and 0 <= rank < BOARD_RANKS


def _can_land(board: BoardState, to_sq: int, side: int) -> bool:
    """目标格是否可落子：空格或敌方棋子（不能吃己方棋子）。"""
    return piece_color(board.squares[to_sq]) != side


def _in_palace(file: int, rank: int, side: int) -> bool:
    """文件/行是否位于指定一方的九宫内。"""
    if not 3 <= file <= 5:
        return False
    if side == RED:
        return 0 <= rank <= 2
    elif side == BLACK:
        return 7 <= rank <= 9
    return False


def _generate_king_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """帅/将：九宫内上下左右一步。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    for step_file, step_rank in _ORTHOGONAL_STEPS:
        target_file = file + step_file
        target_rank = rank + step_rank
        if not _in_palace(target_file, target_rank, side):
            continue
        to_sq = square_index(target_file, target_rank)
        if _can_land(board, to_sq, side):
            moves.append(Move(from_sq, to_sq))
    return moves


def _generate_advisor_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """仕/士：九宫内斜走一步。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    for step_file, step_rank in _DIAGONAL_STEPS:
        target_file = file + step_file
        target_rank = rank + step_rank
        if not _in_palace(target_file, target_rank, side):
            continue
        to_sq = square_index(target_file, target_rank)
        if _can_land(board, to_sq, side):
            moves.append(Move(from_sq, to_sq))
    return moves


def _generate_elephant_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """相/象：田字斜走两格，塞象眼则不能走，且不得过河。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    for step_file, step_rank in _DIAGONAL_STEPS:
        target_file = file + step_file * 2
        target_rank = rank + step_rank * 2
        if not _in_board(target_file, target_rank):
            continue
        # 红相不过河（目标行 <= 4），黑象不过河（目标行 >= 5）
        if side == RED:
            if target_rank > 4:
                continue
        elif target_rank < 5:
            continue
        eye_file = file + step_file
        eye_rank = rank + step_rank
        if board.squares[square_index(eye_file, eye_rank)] != EMPTY:
            continue
        to_sq = square_index(target_file, target_rank)
        if _can_land(board, to_sq, side):
            moves.append(Move(from_sq, to_sq))
    return moves


def _generate_horse_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """马：日字跳，蹩马腿则不能走。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    for step_file, step_rank in _HORSE_STEPS:
        target_file = file + step_file
        target_rank = rank + step_rank
        if not _in_board(target_file, target_rank):
            continue
        # 马腿为马位沿 2 格方向相邻的格
        if abs(step_file) == 2:
            leg_file, leg_rank = file + step_file // 2, rank
        else:
            leg_file, leg_rank = file, rank + step_rank // 2
        if board.squares[square_index(leg_file, leg_rank)] != EMPTY:
            continue
        to_sq = square_index(target_file, target_rank)
        if _can_land(board, to_sq, side):
            moves.append(Move(from_sq, to_sq))
    return moves


def _generate_rook_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """车：横竖滑行，遇子停止，敌方子可吃。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    for step_file, step_rank in _ORTHOGONAL_STEPS:
        target_file = file + step_file
        target_rank = rank + step_rank
        while _in_board(target_file, target_rank):
            to_sq = square_index(target_file, target_rank)
            piece = board.squares[to_sq]
            if piece == EMPTY:
                moves.append(Move(from_sq, to_sq))
            else:
                if piece_color(piece) == -side:
                    moves.append(Move(from_sq, to_sq))
                break
            target_file += step_file
            target_rank += step_rank
    return moves


def _generate_cannon_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """炮：无炮架时只能平移；越过一个炮架后，仅可隔子吃敌方棋子。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    for step_file, step_rank in _ORTHOGONAL_STEPS:
        target_file = file + step_file
        target_rank = rank + step_rank
        screen_seen = False
        while _in_board(target_file, target_rank):
            to_sq = square_index(target_file, target_rank)
            piece = board.squares[to_sq]
            if piece == EMPTY:
                # 炮架之后的空格不可落子（炮只能隔子吃子）
                if not screen_seen:
                    moves.append(Move(from_sq, to_sq))
            elif not screen_seen:
                # 第一子只能作为炮架，不可直接吃
                screen_seen = True
            else:
                # 炮架之后的第二子：敌方子可吃，无论颜色如何均停止
                if piece_color(piece) == -side:
                    moves.append(Move(from_sq, to_sq))
                break
            target_file += step_file
            target_rank += step_rank
    return moves


def _generate_pawn_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """兵/卒：前进一步；过河后（红 rank >= 5 / 黑 rank <= 4）可左右一步。"""
    moves: list[Move] = []
    file = square_file(from_sq)
    rank = square_rank(from_sq)
    forward = 1 if side == RED else -1
    target_rank = rank + forward
    if _in_board(file, target_rank):
        to_sq = square_index(file, target_rank)
        if _can_land(board, to_sq, side):
            moves.append(Move(from_sq, to_sq))
    crossed = rank >= 5 if side == RED else rank <= 4
    if crossed:
        for step_file in (-1, 1):
            target_file = file + step_file
            if not _in_board(target_file, rank):
                continue
            to_sq = square_index(target_file, rank)
            if _can_land(board, to_sq, side):
                moves.append(Move(from_sq, to_sq))
    return moves


# 键为棋子类型（绝对类型，红方常量即类型 1–7），与颜色无关
_GENERATORS: dict[int, Callable[[BoardState, int, int], list[Move]]] = {
    RED_KING: _generate_king_moves,
    RED_ADVISOR: _generate_advisor_moves,
    RED_ELEPHANT: _generate_elephant_moves,
    RED_HORSE: _generate_horse_moves,
    RED_ROOK: _generate_rook_moves,
    RED_CANNON: _generate_cannon_moves,
    RED_PAWN: _generate_pawn_moves,
}


def generate_pseudo_legal(board: BoardState) -> list[Move]:
    """生成 `board.side_to_move` 一方的全部伪合法着法。

    不校验走子后是否被将军，仅校验兵种几何与己方棋子阻挡规则。
    """
    side = board.side_to_move
    moves: list[Move] = []
    for from_sq, piece in enumerate(board.squares):
        if piece_color(piece) != side:
            continue
        generator = _GENERATORS[piece_type(piece)]
        moves.extend(generator(board, from_sq, side))
    return moves


def generate_legal(board: BoardState) -> list[Move]:
    """生成 `board.side_to_move` 一方的全部合法着法。

    在伪合法着法上逐个模拟走子，若走子方的帅/将未被将军则保留；
    模拟后 ``board.side_to_move`` 已翻转为对方，因此显式传入走子方校验。
    """
    legal_moves: list[Move] = []
    for move in generate_pseudo_legal(board):
        undo = board.make_move_unchecked(move)
        mover = undo.prev_side
        try:
            if not is_in_check(board, mover):
                legal_moves.append(move)
        finally:
            board.unmake_move_unchecked(move, undo)
    return legal_moves
