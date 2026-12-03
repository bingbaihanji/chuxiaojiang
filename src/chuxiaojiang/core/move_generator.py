"""伪合法着法生成与合法过滤。

生成规则覆盖帅/将（九宫内直行一步）、仕/士（九宫内斜行一步）、相/象（田字、
塞象眼、不过河）、马（日字、蹩马腿）、车（横竖滑行）、炮（平移与隔炮架吃子）、
兵/卒（前进一步与过河后的横向一步）。合法过滤采用“模拟走子后扫描走子方是否
被将军”的方式，同时覆盖将帅照面规则。

搜索热路径使用 ``geometry`` 预计算表与 ``cached_move`` 复用着法对象；
``filter_legal`` 只对可能影响己方帅/将安全的着法做模拟校验，其余直接放行。
"""

from collections.abc import Callable

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.geometry import (
    ADVISOR_MOVES,
    ELEPHANT_MOVES,
    HORSE_LEG_SQUARES,
    HORSE_MOVES,
    KING_LINE_SQUARES,
    KING_MOVES,
    ORTHOGONAL_RAYS,
    PAWN_MOVES,
)
from chuxiaojiang.core.move import Move, cached_move
from chuxiaojiang.core.piece import BLACK_KING, EMPTY, RED, RED_KING
from chuxiaojiang.core.rule_validator import is_in_check


def _generate_king_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """帅/将：九宫内上下左右一步。"""
    squares = board.squares
    return [
        cached_move(from_sq, to_sq)
        for to_sq in KING_MOVES[side][from_sq]
        if squares[to_sq] * side <= 0
    ]


def _generate_advisor_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """仕/士：九宫内斜走一步。"""
    squares = board.squares
    return [
        cached_move(from_sq, to_sq)
        for to_sq in ADVISOR_MOVES[side][from_sq]
        if squares[to_sq] * side <= 0
    ]


def _generate_elephant_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """相/象：田字斜走两格，塞象眼则不能走，且不得过河。"""
    squares = board.squares
    moves: list[Move] = []
    for to_sq, eye_sq in ELEPHANT_MOVES[side][from_sq]:
        if squares[eye_sq] != EMPTY:
            continue
        if squares[to_sq] * side <= 0:
            moves.append(cached_move(from_sq, to_sq))
    return moves


def _generate_horse_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """马：日字跳，蹩马腿则不能走。"""
    squares = board.squares
    moves: list[Move] = []
    for to_sq, leg_sq in HORSE_MOVES[from_sq]:
        if squares[leg_sq] != EMPTY:
            continue
        if squares[to_sq] * side <= 0:
            moves.append(cached_move(from_sq, to_sq))
    return moves


def _generate_rook_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """车：横竖滑行，遇子停止，敌方子可吃。"""
    squares = board.squares
    moves: list[Move] = []
    for ray in ORTHOGONAL_RAYS[from_sq]:
        for to_sq in ray:
            piece = squares[to_sq]
            if piece == EMPTY:
                moves.append(cached_move(from_sq, to_sq))
            else:
                if piece * side < 0:
                    moves.append(cached_move(from_sq, to_sq))
                break
    return moves


def _generate_cannon_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """炮：无炮架时只能平移；越过一个炮架后，仅可隔子吃敌方棋子。"""
    squares = board.squares
    moves: list[Move] = []
    for ray in ORTHOGONAL_RAYS[from_sq]:
        screen_seen = False
        for to_sq in ray:
            piece = squares[to_sq]
            if piece == EMPTY:
                # 炮架之后的空格不可落子（炮只能隔子吃子）
                if not screen_seen:
                    moves.append(cached_move(from_sq, to_sq))
            elif not screen_seen:
                # 第一子只能作为炮架，不可直接吃
                screen_seen = True
            else:
                # 炮架之后的第二子：敌方子可吃，无论颜色如何均停止
                if piece * side < 0:
                    moves.append(cached_move(from_sq, to_sq))
                break
    return moves


def _generate_pawn_moves(board: BoardState, from_sq: int, side: int) -> list[Move]:
    """兵/卒：前进一步；过河后（红 rank >= 5 / 黑 rank <= 4）可左右一步。"""
    squares = board.squares
    return [
        cached_move(from_sq, to_sq)
        for to_sq in PAWN_MOVES[side][from_sq]
        if squares[to_sq] * side <= 0
    ]


# 下标为兵种绝对值：1 帅/将、2 仕/士、3 相/象、4 马、5 车、6 炮、7 兵/卒。
_GENERATORS: tuple[Callable[[BoardState, int, int], list[Move]] | None, ...] = (
    None,
    _generate_king_moves,
    _generate_advisor_moves,
    _generate_elephant_moves,
    _generate_horse_moves,
    _generate_rook_moves,
    _generate_cannon_moves,
    _generate_pawn_moves,
)


def generate_pseudo_legal(board: BoardState) -> list[Move]:
    """生成 `board.side_to_move` 一方的全部伪合法着法。

    不校验走子后是否被将军，仅校验兵种几何与己方棋子阻挡规则。
    """
    side = board.side_to_move
    squares = board.squares
    moves: list[Move] = []
    for from_sq, piece in enumerate(squares):
        if piece * side <= 0:
            # 空格或敌方棋子
            continue
        generator = _GENERATORS[piece if piece > 0 else -piece]
        assert generator is not None
        moves.extend(generator(board, from_sq, side))
    return moves


def _simulate_filter(board: BoardState, moves: list[Move]) -> list[Move]:
    """逐手模拟走子，保留走子后己方帅/将未被将军的着法。"""
    legal_moves: list[Move] = []
    for move in moves:
        undo = board.make_move_unchecked(move)
        mover = undo.prev_side
        try:
            if not is_in_check(board, mover):
                legal_moves.append(move)
        finally:
            board.unmake_move_unchecked(move, undo)
    return legal_moves


def filter_legal(
    board: BoardState,
    moves: list[Move],
    *,
    in_check: bool | None = None,
) -> list[Move]:
    """对当前走子方的伪合法着法做合法性过滤，保持原顺序。

    当走子方未被将军时，只有以下着法可能改变己方帅/将安全，需要模拟校验：

    - 帅/将本身的移动；
    - 起终点位于己方帅/将同行/同列的着法（挡子、抽子、炮架变化）；
    - 起点位于己方帅/将“马腿格”的着法（移开马腿可能暴露马将）。

    其余着法直接判定合法，避免每手一次全盘攻击扫描。``in_check`` 传入
    调用方已知的结果（如静态搜索已判定未将军）时可省去一次扫描。
    """
    side = board.side_to_move
    if in_check is None:
        try:
            in_check = is_in_check(board, side)
        except ValueError:
            # 缺帅/将的非法局面：保持旧行为，由逐手模拟抛出同样的错误。
            return _simulate_filter(board, moves)
    if in_check:
        return _simulate_filter(board, moves)

    squares = board.squares
    king_square = squares.index(RED_KING if side == RED else BLACK_KING)
    line = KING_LINE_SQUARES[king_square]
    horse_legs = HORSE_LEG_SQUARES[king_square]
    legal_moves: list[Move] = []
    for move in moves:
        if (
            move.from_sq != king_square
            and move.from_sq not in line
            and move.from_sq not in horse_legs
            and move.to_sq not in line
        ):
            legal_moves.append(move)
            continue
        undo = board.make_move_unchecked(move)
        mover = undo.prev_side
        try:
            if not is_in_check(board, mover):
                legal_moves.append(move)
        finally:
            board.unmake_move_unchecked(move, undo)
    return legal_moves


def generate_legal(board: BoardState) -> list[Move]:
    """生成 `board.side_to_move` 一方的全部合法着法。

    在伪合法着法上做合法性过滤；模拟后 ``board.side_to_move`` 已翻转为
    对方，因此显式传入走子方校验。
    """
    return filter_legal(board, generate_pseudo_legal(board))
