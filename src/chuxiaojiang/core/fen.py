"""标准中国象棋 FEN 解析与序列化。

方言固定为：``<rank 9>...<rank 0> <w|b> - - <halfmove> <fullmove>``，
与 ICCS/UCCI 工具链一致：走子方 ``w`` 为红（+1）、``b`` 为黑（-1），
第三、四字段为 ``- -`` 占位符（解析时忽略），半回合与全回合字段可缺省
（分别默认 0 / 1）。局面字段自上而下共 10 行，每行恰好 9 个格位。
"""

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.piece import (
    BLACK,
    EMPTY,
    FEN_TO_PIECE,
    PIECE_TO_FEN,
    RED,
    piece_color,
    piece_type,
)
from chuxiaojiang.notation.iccs import BOARD_FILES, BOARD_RANKS, BOARD_SIZE, square_index

START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"


def _parse_int_field(text: str, name: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{name} 字段不是合法整数: {text!r}") from None


def parse_fen(fen: str) -> BoardState:
    """解析标准象棋 FEN，返回已计算 Zobrist 键的棋盘状态。"""
    fields = fen.split()
    if len(fields) < 2:
        raise ValueError(f"FEN 至少需要『局面』与『走子方』两个字段: {fen!r}")
    placement = fields[0]
    rank_segments = placement.split("/")
    if len(rank_segments) != BOARD_RANKS:
        raise ValueError(
            f"FEN 局面字段必须有 {BOARD_RANKS} 行，实际 {len(rank_segments)} 行: {placement!r}"
        )

    squares = [EMPTY] * BOARD_SIZE
    for row, segment in enumerate(rank_segments):
        rank = BOARD_RANKS - 1 - row
        file = 0
        for ch in segment:
            if ch in "123456789":
                file += int(ch)
            elif ch in FEN_TO_PIECE:
                if file >= BOARD_FILES:
                    raise ValueError(f"第 {rank} 行超过 {BOARD_FILES} 列: {segment!r}")
                squares[square_index(file, rank)] = FEN_TO_PIECE[ch]
                file += 1
            else:
                raise ValueError(f"第 {rank} 行含非法 FEN 字符 {ch!r}: {placement!r}")
            if file > BOARD_FILES:
                raise ValueError(f"第 {rank} 行超过 {BOARD_FILES} 列: {segment!r}")
        if file != BOARD_FILES:
            raise ValueError(
                f"第 {rank} 行格位数为 {file}，应为 {BOARD_FILES}: {segment!r}"
            )

    side_text = fields[1]
    if side_text == "w":
        side_to_move = RED
    elif side_text == "b":
        side_to_move = BLACK
    else:
        raise ValueError(f"FEN 走子方字段非法: {side_text!r}，应为 'w' 或 'b'")

    halfmove_clock = _parse_int_field(fields[4], "半回合") if len(fields) >= 5 else 0
    if halfmove_clock < 0:
        raise ValueError(f"半回合字段不能为负数: {fields[4]!r}")
    fullmove_number = _parse_int_field(fields[5], "全回合") if len(fields) >= 6 else 1
    if fullmove_number < 1:
        raise ValueError(f"全回合字段必须不小于 1: {fields[5]!r}")

    board = BoardState(
        squares=squares,
        side_to_move=side_to_move,
        halfmove_clock=halfmove_clock,
        fullmove_number=fullmove_number,
    )
    board.recompute_zobrist()
    return board


def serialize_fen(board: BoardState) -> str:
    """按 rank 9 → 0 序列化棋盘状态，输出与 ``parse_fen`` 可往返的 FEN。"""
    rank_texts: list[str] = []
    for rank in range(BOARD_RANKS - 1, -1, -1):
        parts: list[str] = []
        empty_count = 0
        for file in range(BOARD_FILES):
            piece = board.squares[square_index(file, rank)]
            if piece == EMPTY:
                empty_count += 1
                continue
            if empty_count:
                parts.append(str(empty_count))
                empty_count = 0
            char = PIECE_TO_FEN.get(piece_type(piece))
            if char is None:
                raise ValueError(f"无法序列化的棋子编码: {piece}")
            if piece_color(piece) == BLACK:
                char = char.lower()
            parts.append(char)
        if empty_count:
            parts.append(str(empty_count))
        rank_texts.append("".join(parts))

    if board.side_to_move == RED:
        side_text = "w"
    elif board.side_to_move == BLACK:
        side_text = "b"
    else:
        raise ValueError(f"非法走子方编码: {board.side_to_move}")

    return (
        f"{'/'.join(rank_texts)} {side_text} - - "
        f"{board.halfmove_clock} {board.fullmove_number}"
    )
