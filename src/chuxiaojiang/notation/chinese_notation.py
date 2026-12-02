"""中文纵线记谱解析。

把「炮二平五」「马８进７」「前车平七」等中文纵线记谱解析为当前走子方
的合法 ``Move``。解析只负责识别记谱语义（棋子兵种、来源纵线或前后序号、
行进方向、目标纵线或步数）；落点是否合法、几何形状是否成立，一律由
``core.move_generator.generate_legal`` 判定，本模块不重复实现规则。

记谱约定：

- 直行兵种（帅/将、车、炮、兵/卒）：``进/退`` 后接步数，``平`` 后接目标纵线；
- 斜行兵种（马、相/象、仕/士）：``进/退`` 后接目标纵线，没有 ``平``；
- 红方纵线 n 对应内部 file ``9 - n``，黑方纵线 n 对应内部 file ``n - 1``；
- 同一纵线同兵种多子时用 ``前/中/后``（前 = 朝对方方向，红方内部 rank 大、
  黑方内部 rank 小）或序号前缀消歧，无法唯一定位时抛 ``ValueError``。

``side_to_move`` 是权威走子方。函数不修改传入的 ``board``；若
``board.side_to_move`` 与之不一致，只在内部复制棋盘（棋子摆放 + 参数走子方）
并重建 Zobrist 键，用于合法着法生成与落点匹配。
"""

from typing import NamedTuple

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.fen import serialize_fen
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.move_generator import generate_legal
from chuxiaojiang.core.piece import (
    BLACK,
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
from chuxiaojiang.notation.iccs import (
    BOARD_FILES,
    BOARD_RANKS,
    square_file,
    square_index,
    square_rank,
)

__all__ = ["format_chinese_move", "format_round_move", "parse_chinese_move"]

# 棋子字 → 兵种编码。颜色由 side_to_move 决定，红黑两套字形都映射到同一兵种，
# 因此「帅/将」「仕/士」「相/象」「兵/卒」以及繁体字均可互换使用。
_PIECE_CHARS: dict[str, int] = {
    "帅": RED_KING,
    "帥": RED_KING,
    "将": RED_KING,
    "將": RED_KING,
    "仕": RED_ADVISOR,
    "士": RED_ADVISOR,
    "相": RED_ELEPHANT,
    "象": RED_ELEPHANT,
    "马": RED_HORSE,
    "馬": RED_HORSE,
    "车": RED_ROOK,
    "車": RED_ROOK,
    "炮": RED_CANNON,
    "砲": RED_CANNON,
    "兵": RED_PAWN,
    "卒": RED_PAWN,
}

# 生成中文记谱时按走子方选择字形；黑方使用阿拉伯数字记纵线/步数。
_SIDE_PIECE_CHARS: dict[int, dict[int, str]] = {
    RED: {
        RED_KING: "帅",
        RED_ADVISOR: "仕",
        RED_ELEPHANT: "相",
        RED_HORSE: "马",
        RED_ROOK: "车",
        RED_CANNON: "炮",
        RED_PAWN: "兵",
    },
    BLACK: {
        RED_KING: "将",
        RED_ADVISOR: "士",
        RED_ELEPHANT: "象",
        RED_HORSE: "马",
        RED_ROOK: "车",
        RED_CANNON: "炮",
        RED_PAWN: "卒",
    },
}

_CN_DIGITS = "一二三四五六七八九"

# 中文数字、全角数字 → ASCII 数字；半角数字由 translate 原样保留。
_DIGIT_TRANSLATION = str.maketrans(
    {
        **{ch: str(value) for value, ch in enumerate("一二三四五六七八九", start=1)},
        **{ch: str(value) for value, ch in enumerate("１２３４５６７８９", start=1)},
    }
)

_ACTION_FORWARD = "进"
_ACTION_RETREAT = "退"
_ACTION_SIDEWAYS = "平"
_FORWARD_ACTION_CHARS = frozenset({_ACTION_FORWARD, "進"})
_ACTION_CHARS = _FORWARD_ACTION_CHARS | {_ACTION_RETREAT, _ACTION_SIDEWAYS}

_PREFIX_CHARS = frozenset({"前", "中", "后"})

# 按直线距离记录步数的兵种；其余（马/相/仕）按目标纵线记录。
_STRAIGHT_PIECE_TYPES = frozenset({RED_KING, RED_ROOK, RED_CANNON, RED_PAWN})

# 记谱两端可能出现的引号、标点与将军/妙着标记，解析前统一剥离。
_EDGE_CHARS = " \t\r\n\"'`“”‘’。，,.;；！!？?+#"


class _ParsedNotation(NamedTuple):
    """一条已切分但尚未落点匹配的记谱。"""

    piece_type: int
    prefix: str
    source_label: int
    action: int
    argument: int


def _is_digit_char(char: str) -> bool:
    """是否为归一化后的 ASCII 数字 1..9（纵线/步数不使用 0）。"""
    return len(char) == 1 and "1" <= char <= "9"


def _normalize_chinese_digits(text: str) -> str:
    """把中文数字（一…九）与全角数字（１…９）统一转换为 ASCII 数字。"""
    return text.translate(_DIGIT_TRANSLATION)


def _file_label(file_index: int, side: int) -> int:
    """内部 file 坐标 → 该方记谱纵线号（红方从右到左，黑方从左到右）。"""
    return BOARD_FILES - file_index if side == RED else file_index + 1


def _parse_notation(text: str) -> _ParsedNotation:
    """按语法切分记谱文本；不校验棋子是否存在或着法是否合法。"""
    normalized = _normalize_chinese_digits(text.strip().strip(_EDGE_CHARS))
    if not normalized:
        raise ValueError("记谱为空")

    piece_positions = [index for index, char in enumerate(normalized) if char in _PIECE_CHARS]
    if not piece_positions:
        raise ValueError("缺少棋子字（帅/将/仕/士/相/象/马/车/炮/兵/卒）")
    if len(piece_positions) > 1:
        raise ValueError("含多个棋子字")
    piece_position = piece_positions[0]
    piece_type_value = _PIECE_CHARS[normalized[piece_position]]

    prefix = normalized[:piece_position]
    if len(prefix) > 1:
        raise ValueError(f"棋子字前最多允许一个前缀，实际为 {prefix!r}")
    if prefix and prefix not in _PREFIX_CHARS and not _is_digit_char(prefix):
        raise ValueError(f"非法前缀 {prefix!r}（仅支持 前/中/后 或序号 1..9）")

    remainder = normalized[piece_position + 1 :]
    action_position = next(
        (index for index, char in enumerate(remainder) if char in _ACTION_CHARS), None
    )
    if action_position is None:
        raise ValueError("缺少动作字（进/退/平）")

    source_text = remainder[:action_position]
    argument_text = remainder[action_position + 1 :]
    if len(source_text) > 1 or (source_text and not _is_digit_char(source_text)):
        raise ValueError(f"来源纵线非法 {source_text!r}（应为 1..9）")
    if len(argument_text) != 1 or not _is_digit_char(argument_text):
        raise ValueError(f"目标数字非法 {argument_text!r}（应为单个 1..9 数字）")
    if not prefix and not source_text:
        raise ValueError("缺少来源纵线或前/中/后前缀，无法定位棋子")

    action_char = remainder[action_position]
    if action_char == _ACTION_SIDEWAYS:
        action = 0
    elif action_char in _FORWARD_ACTION_CHARS:
        action = 1
    elif action_char == _ACTION_RETREAT:
        action = -1
    else:
        # _ACTION_CHARS 与上述分支必须保持同步，理论上不可达。
        raise ValueError(f"无法识别的动作字 {action_char!r}")

    if action == 0 and piece_type_value not in _STRAIGHT_PIECE_TYPES:
        raise ValueError("斜行兵种（马/相/仕）不能使用『平』")

    return _ParsedNotation(
        piece_type=piece_type_value,
        prefix=prefix,
        source_label=int(source_text) if source_text else 0,
        action=action,
        argument=int(argument_text),
    )


def _prefix_matches(
    board: BoardState, from_sq: int, side: int, piece_type_value: int, prefix: str
) -> bool:
    """判断前/中/后/序号前缀是否指向 ``from_sq`` 上的棋子。

    前缀只在同一纵线上存在至少两枚同方同兵种棋子时生效；排序按
    “前 = 朝对方方向”：红方内部 rank 由大到小，黑方由小到大。
    ``中`` 仅在奇数枚同线棋子时有效，取正中间一枚。
    """
    file_index = square_file(from_sq)
    ranks: list[int] = []
    for rank in range(BOARD_RANKS):
        piece = board.piece_at(square_index(file_index, rank))
        if piece_color(piece) == side and piece_type(piece) == piece_type_value:
            ranks.append(rank)
    if len(ranks) < 2:
        return False

    front_to_back = sorted(ranks, reverse=(side == RED))
    position = front_to_back.index(square_rank(from_sq))
    if prefix == "前":
        return position == 0
    if prefix == "后":
        return position == len(front_to_back) - 1
    if prefix == "中":
        return len(front_to_back) % 2 == 1 and position == len(front_to_back) // 2
    if _is_digit_char(prefix):
        return position == int(prefix) - 1
    return False


def _move_matches(
    board: BoardState, move: Move, side: int, notation: _ParsedNotation
) -> bool:
    """合法着法是否满足记谱描述的兵种、来源、前缀、方向与落点。"""
    piece = board.piece_at(move.from_sq)
    if piece_color(piece) != side or piece_type(piece) != notation.piece_type:
        return False

    from_file = square_file(move.from_sq)
    from_rank = square_rank(move.from_sq)
    to_file = square_file(move.to_sq)
    to_rank = square_rank(move.to_sq)

    if notation.source_label and _file_label(from_file, side) != notation.source_label:
        return False
    if notation.prefix and not _prefix_matches(
        board, move.from_sq, side, notation.piece_type, notation.prefix
    ):
        return False

    if notation.action == 0:
        return to_rank == from_rank and _file_label(to_file, side) == notation.argument

    if to_rank == from_rank:
        return False
    forward = to_rank > from_rank if side == RED else to_rank < from_rank
    if (notation.action > 0) != forward:
        return False

    if notation.piece_type in _STRAIGHT_PIECE_TYPES:
        return abs(to_rank - from_rank) == notation.argument
    return _file_label(to_file, side) == notation.argument


def _board_for_side(board: BoardState, side: int) -> BoardState:
    """返回按指定走子方生成合法着法所用的棋盘；不修改传入棋盘。

    走子方一致时直接复用入参；不一致时复制棋子摆放与计步字段，使用参数
    走子方并重建 Zobrist 键。
    """
    if board.side_to_move == side:
        return board
    copied = BoardState(
        squares=list(board.squares),
        side_to_move=side,
        halfmove_clock=board.halfmove_clock,
        fullmove_number=board.fullmove_number,
    )
    copied.recompute_zobrist()
    return copied


def _notation_error(
    text: str, board: BoardState, reason: str, side_to_move: int | None = None
) -> ValueError:
    """构造带原文与局面 FEN 的解析失败异常；走子方不一致时补充解析视角。"""
    message = f"无法解析中文纵线记谱 {text!r}：{reason}；局面 FEN: {serialize_fen(board)}"
    if side_to_move is not None and board.side_to_move != side_to_move:
        side_name = "红" if side_to_move == RED else "黑"
        message += f"；解析走子方：{side_name}"
    return ValueError(message)


def parse_chinese_move(board: BoardState, side_to_move: int, text: str) -> Move:
    """把中文纵线记谱解析为当前局面下的合法 ``Move``。

    Args:
        board: 当前棋盘局面；函数只读该棋盘，不修改任何字段。
        side_to_move: 走子方（+1 红 / -1 黑），同时决定记谱纵线换算方向。
        text: 中文纵线记谱，如 ``炮二平五``、``马８进７``、``前车平七``。

    Returns:
        ``generate_legal`` 中唯一匹配的合法着法。

    Raises:
        ValueError: 记谱格式非法、无法唯一定位棋子/落点，或没有任何
            匹配的合法着法；消息包含原文与局面 FEN。
    """
    if side_to_move not in (RED, BLACK):
        raise ValueError(f"非法走子方: {side_to_move!r}（应为 +1 红 / -1 黑）")
    if not isinstance(text, str):
        raise ValueError(
            f"中文纵线记谱必须是字符串: {text!r}；局面 FEN: {serialize_fen(board)}"
        )

    try:
        notation = _parse_notation(text)
    except ValueError as exc:
        raise _notation_error(text, board, str(exc), side_to_move) from None

    # side_to_move 为权威走子方；不一致时用临时副本生成合法着法，绝不修改入参。
    view = _board_for_side(board, side_to_move)
    matches = [
        move
        for move in generate_legal(view)
        if _move_matches(view, move, side_to_move, notation)
    ]
    if not matches:
        raise _notation_error(
            text, board, "当前局面没有匹配的合法着法", side_to_move
        )
    if len(matches) > 1:
        matched = ", ".join(move.iccs() for move in matches)
        raise _notation_error(
            text,
            board,
            f"匹配到 {len(matches)} 个合法着法（{matched}），无法唯一确定",
            side_to_move,
        )
    return matches[0]


def _chinese_number(value: int) -> str:
    """1..999 → 中文数字，用于回合序号；超出范围退回阿拉伯数字。"""
    if not 1 <= value <= 999:
        return str(value)
    if value < 10:
        return _CN_DIGITS[value - 1]
    if value == 10:
        return "十"
    if value < 20:
        return "十" + _CN_DIGITS[value - 11]
    if value < 100:
        tens, ones = divmod(value, 10)
        return _CN_DIGITS[tens - 1] + "十" + (_CN_DIGITS[ones - 1] if ones else "")
    hundreds, remainder = divmod(value, 100)
    prefix = _CN_DIGITS[hundreds - 1] + "百"
    if remainder == 0:
        return prefix
    if remainder < 10:
        return prefix + "零" + _CN_DIGITS[remainder - 1]
    return prefix + _chinese_number(remainder)


def _side_number(value: int, side: int) -> str:
    """红方用中文数字，黑方用阿拉伯数字。"""
    return _chinese_number(value) if side == RED else str(value)


def _same_file_positions(
    board: BoardState, side: int, piece_type_value: int, file_index: int
) -> list[int]:
    """返回同一纵线上同方同兵种的 rank 列表，前 = 朝对方方向。"""
    ranks = [
        rank
        for rank in range(BOARD_RANKS)
        if piece_color(board.piece_at(square_index(file_index, rank))) == side
        and piece_type(board.piece_at(square_index(file_index, rank))) == piece_type_value
    ]
    return sorted(ranks, reverse=(side == RED))


def _source_text(
    board: BoardState,
    side: int,
    piece_type_value: int,
    move: Move,
) -> tuple[str, bool]:
    """生成来源文本；第二项表示是否为前/中/后前缀（前缀放在棋子字前）。"""
    from_file = square_file(move.from_sq)
    positions = _same_file_positions(board, side, piece_type_value, from_file)
    if len(positions) == 1:
        return _side_number(_file_label(from_file, side), side), False
    position = positions.index(square_rank(move.from_sq))
    if len(positions) == 2:
        return ("前" if position == 0 else "后"), True
    if len(positions) == 3:
        return ("前", "中", "后")[position], True
    if position == 0:
        return "前", True
    if position == len(positions) - 1:
        return "后", True
    return _side_number(position + 1, side), True


def format_chinese_move(board: BoardState, side_to_move: int, move: Move) -> str:
    """把一个合法着法格式化为中文纵线记谱。

    红方使用中文数字与中文棋子字，黑方使用阿拉伯数字与黑方棋子字；同纵线
    同兵种多子时按前/中/后或序号消歧。函数只读 ``board``，不修改棋盘。

    Raises:
        ValueError: 走子方非法、起点无子、棋子不属于走子方，或着法几何非法。
    """
    if side_to_move not in (RED, BLACK):
        raise ValueError(f"非法走子方: {side_to_move!r}")
    piece = board.piece_at(move.from_sq)
    if piece == 0:
        raise ValueError(f"着法起点无棋子: {move.iccs()}")
    if piece_color(piece) != side_to_move:
        raise ValueError(f"棋子不属于走子方: {move.iccs()}")
    piece_type_value = piece_type(piece)
    piece_char = _SIDE_PIECE_CHARS[side_to_move][piece_type_value]

    from_rank = square_rank(move.from_sq)
    to_file = square_file(move.to_sq)
    to_rank = square_rank(move.to_sq)
    source, is_prefix = _source_text(board, side_to_move, piece_type_value, move)
    piece_and_source = (
        f"{source}{piece_char}" if is_prefix else f"{piece_char}{source}"
    )

    if piece_type_value in _STRAIGHT_PIECE_TYPES:
        if to_rank == from_rank:
            action = _ACTION_SIDEWAYS
            argument = _file_label(to_file, side_to_move)
        else:
            forward = to_rank > from_rank if side_to_move == RED else to_rank < from_rank
            action = _ACTION_FORWARD if forward else _ACTION_RETREAT
            argument = abs(to_rank - from_rank)
    else:
        if to_rank == from_rank:
            raise ValueError(f"斜行兵种着法不得同行: {move.iccs()}")
        forward = to_rank > from_rank if side_to_move == RED else to_rank < from_rank
        action = _ACTION_FORWARD if forward else _ACTION_RETREAT
        argument = _file_label(to_file, side_to_move)

    return f"{piece_and_source}{action}{_side_number(argument, side_to_move)}"


def format_round_move(round_number: int, side: int, notation: str) -> str:
    """格式化为控制台回合行；红方带回合号，黑方缩进。"""
    if side == RED:
        return f"第{_chinese_number(round_number)}回合: 红: {notation}"
    return f"          黑: {notation}"
