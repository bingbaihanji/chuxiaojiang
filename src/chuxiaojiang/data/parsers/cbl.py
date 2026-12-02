"""CBL（CCBridge 棋谱）解析器。

解析流程与参考实现 ``chineseChess/src/core/Cbl.cpp`` 对齐：

1. 解压 ``CCBridge`` 容器；解压失败但文件长度足够时回退为裸数据切片。
2. 从偏移 32 起扫描棋局头部（四字段 ``[flags][0][1][titleLen]`` 与
   两字段 ``[flags][titleLen]`` 两种变体），标题前 32 字节为起始局面槽位块
   （红 16 槽在前、黑 16 槽在后）。
3. 标题结束后 512 字节窗口内定位 ``u32 count + 6×count`` 着法记录数组，
   按层数深度优先还原变着树，取每层首子为主线；建树失败时退化为连续层数前缀。
4. 用 ``GameState`` 逐手回放主线校验合法性，先按首手棋子的颜色推断先行方，
   失败后尝试另一方；仍非法则跳过该候选。
5. 标题后的长度前缀字符串提供日期/棋手元数据，记录数组之后的注释区提供
   ``红胜``/``黑胜``/``和棋`` 等结果关键词。

模块只产出 ``GameRecord``，不实现规则本身：合法性判断由 ``core`` 的伪合法
生成与将军扫描组合完成（与 ``GameState.is_legal`` 等价，但避免每手重复模拟
全部合法着法）。
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

from chuxiaojiang.core.board import BoardState
from chuxiaojiang.core.fen import serialize_fen
from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.move_generator import generate_pseudo_legal
from chuxiaojiang.core.piece import EMPTY, RED, RED_KING, piece_color, piece_type
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.data.game_record import GameRecord, make_game_id, normalize_result
from chuxiaojiang.notation.iccs import square_index

_CC_BRIDGE_MAGIC = b"CCBridge"
_MAX_RAW_SIZE = 128 * 1024 * 1024
_START_BLOCK_SIZE = 32
_TITLE_MIN_LENGTH = 3
_TITLE_MAX_LENGTH = 200
_RECORD_SEARCH_WINDOW = 512
_MAX_RECORDS = 4000
_MAX_PLY = 400
_METADATA_MAX_LENGTH = 100
_RESULT_SEARCH_WINDOW = 1024

# 起始局面 32 槽的兵种序列：红 16 槽在前、黑 16 槽在后。
# 1=帅/将 2=仕/士 3=相/象 4=马 5=车 6=炮 7=兵/卒
_SLOT_TYPES: tuple[int, ...] = (
    5, 4, 3, 2, 1, 2, 3, 4, 5,
    6, 6,
    7, 7, 7, 7, 7,
    5, 4, 3, 2, 1, 2, 3, 4, 5,
    6, 6,
    7, 7, 7, 7, 7,
)

_RECORD_SIZE = 6
_RECORD_COUNT_OFFSET = 4  # 记录数 u32 位于记录数组起始前 4 字节
_ARCHIVE_DATA_OFFSET = 20

# 结果行必须整行命中；变着/评注行因无法整行匹配而被自然排除。
_RESULT_LINE_RE = re.compile(r"^(红方胜|黑方胜|红先胜|黑先胜|红胜|黑胜|和棋|和局)$")
# 布局/开局/残局类词用于排除“两个非日期字符串回退”时的非棋手文本（如“屏风马”）。
_LAYOUT_WORDS = (
    "当头炮", "屏风马", "顺炮", "列炮", "单提马", "反宫马", "仙人指路", "飞相",
    "起马", "过宫炮", "中炮", "士角炮", "五六炮", "五七炮", "五八炮", "巡河车",
    "河头马", "拐角马", "两头蛇", "担子炮", "龟背炮", "鸳鸯炮", "穿宫马", "单边马",
    "边马", "边炮", "边兵", "底炮", "空心炮", "沉底炮", "重炮", "天地炮", "马后炮",
    "双车错", "布局", "开局", "残局", "横车", "直车", "士相", "破", "局",
)

_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\d{4}年\d{1,2}月\d{1,2}日"),
    re.compile(r"\d{4}年\d{1,2}月"),
    re.compile(r"\d{4}-\d{1,2}-\d{1,2}"),
    re.compile(r"\d{2,4}-\d{1,2}-\d{1,2}"),
    re.compile(r"\d{4}\.\d{1,2}\.\d{1,2}"),
    re.compile(r"\d{1,2}/\d{1,2}/\d{4}"),
)


class CblParseError(Exception):
    """CBL 文件级解析失败（容器损坏、头部异常或未识别到棋局）。"""


@dataclass(frozen=True, slots=True)
class _Record:
    """一条 CBL 着法记录：层数 + 起止内部索引。"""

    ply: int
    from_sq: int
    to_sq: int


@dataclass(frozen=True, slots=True)
class _Metadata:
    """标题后长度前缀字符串中提取的元数据。"""

    date: str | None
    red_player: str | None
    black_player: str | None
    texts: tuple[str, ...]


def parse_cbl_file(path: Path, *, root: Path, source: str) -> list[GameRecord]:
    """解析单个 CBL 文件；``file_path`` 取相对 ``root`` 的 POSIX 路径。"""
    relative = _relative_posix(path, root)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CblParseError(f"{relative}: 读取失败（{exc}）") from exc
    return parse_cbl_bytes(data, file_path=relative, source=source)


def parse_cbl_bytes(data: bytes, *, file_path: str, source: str) -> list[GameRecord]:
    """解析 CBL 归档字节。

    Raises:
        CblParseError: 容器格式错误、解压失败、未识别到任何棋局，或回放阶段
            出现规则层异常（异常文本附带相对路径）。
    """
    raw = _decompress_archive(data, file_path)
    try:
        return _scan_games(raw, file_path=file_path, source=source)
    except CblParseError:
        raise
    except ValueError as exc:
        raise CblParseError(f"{file_path}: 棋局解析失败（{exc}）") from exc


def scan_cbl_directory(root: Path) -> tuple[list[GameRecord], list[tuple[str, str]]]:
    """扫描目录下全部 ``.cbl``。

    Returns:
        ``(全部 GameRecord, [(相对路径, 失败原因), ...])``；单个文件失败不中断扫描。
    """
    records: list[GameRecord] = []
    failures: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*.cbl")):
        relative = _relative_posix(path, root)
        parts = relative.split("/")
        source = parts[0] if len(parts) > 1 else "其他"
        try:
            records.extend(parse_cbl_file(path, root=root, source=source))
        except CblParseError as exc:
            reason = str(exc)
            if relative not in reason:
                reason = f"{relative}: {reason}"
            failures.append((relative, reason))
    return records, failures


def _relative_posix(path: Path, root: Path) -> str:
    """返回相对 ``root`` 的 POSIX 路径；无法相对化时退回文件名。"""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _read_u32(data: bytes, offset: int) -> int:
    """按小端序读取 32 位无符号整数。"""
    return struct.unpack_from("<I", data, offset)[0]


def _decompress_archive(data: bytes, file_path: str) -> bytes:
    """校验 CCBridge 容器并返回解压后的裸数据。"""
    if len(data) < 24 or data[:8] != _CC_BRIDGE_MAGIC:
        raise CblParseError(f"{file_path}: 不是 CCBridge (.cbl) 文件")
    raw_size = _read_u32(data, 16)
    if raw_size == 0 or raw_size > _MAX_RAW_SIZE:
        raise CblParseError(f"{file_path}: CBL 头部数据长度异常（{raw_size}）")
    try:
        raw = zlib.decompress(data[_ARCHIVE_DATA_OFFSET:])
        if len(raw) > raw_size or len(raw) > _MAX_RAW_SIZE:
            raise CblParseError(
                f"{file_path}: 解压长度异常（声明 {raw_size}，实际 {len(raw)}）"
            )
        return raw
    except zlib.error:
        if len(data) < raw_size + _ARCHIVE_DATA_OFFSET:
            raise CblParseError(f"{file_path}: CBL 解压失败") from None
        raw = data[_ARCHIVE_DATA_OFFSET : _ARCHIVE_DATA_OFFSET + raw_size]
        if len(raw) != raw_size:
            raise CblParseError(f"{file_path}: 裸数据长度异常") from None
        return raw


def _decode_start_board(block: bytes) -> list[int] | None:
    """把 32 字节起始局面槽位块解码为内部棋盘数组。

    CBL 槽位：高 4 位 file 1..9、低 4 位 rank 1..10（10 为红方底线），
    内部坐标 ``file = cbl_file - 1``、``rank = 10 - cbl_rank``。
    无效槽位、重复落子、缺少任一方将/帅或棋子少于 2 枚时返回 ``None``。
    """
    if len(block) != _START_BLOCK_SIZE:
        return None
    squares = [EMPTY] * 90
    pieces = 0
    red_king = False
    black_king = False
    for slot, value in enumerate(block):
        if value == 0:
            continue
        cbl_file = value >> 4
        cbl_rank = value & 0x0F
        if not 1 <= cbl_file <= 9 or not 1 <= cbl_rank <= 10:
            return None
        square = square_index(cbl_file - 1, 10 - cbl_rank)
        if squares[square] != EMPTY:
            return None
        piece_type = _SLOT_TYPES[slot]
        squares[square] = piece_type if slot < 16 else -piece_type
        pieces += 1
        if piece_type == 1:
            if slot < 16:
                red_king = True
            else:
                black_king = True
    if pieces < 2 or not red_king or not black_king:
        return None
    return squares


def _is_title(raw: bytes, offset: int, length: int) -> bool:
    """标题为 3..200 字节的可打印文本（不含控制字符与 DEL）。"""
    if not _TITLE_MIN_LENGTH <= length <= _TITLE_MAX_LENGTH:
        return False
    if offset + length > len(raw):
        return False
    return all(byte >= 0x20 and byte != 0x7F for byte in raw[offset : offset + length])


def _detect_header(raw: bytes, offset: int) -> tuple[int, int] | None:
    """识别头部变体，返回 ``(标题偏移, 标题长度)`` 或 ``None``。"""
    field_a = _read_u32(raw, offset)
    field_b = _read_u32(raw, offset + 4)
    field_c = _read_u32(raw, offset + 8)
    field_d = _read_u32(raw, offset + 12)
    if field_b == 0 and field_c == 1 and _TITLE_MIN_LENGTH <= field_d <= _TITLE_MAX_LENGTH:
        return offset + 16, field_d
    if field_a <= 16 and _TITLE_MIN_LENGTH <= field_b <= _TITLE_MAX_LENGTH:
        return offset + 8, field_b
    return None


def _decode_move_square(value: int) -> int | None:
    """单字节着法坐标（高 4 位 file 0..8、低 4 位 rank 0..9）转内部索引。"""
    file = value >> 4
    rank_low = value & 0x0F
    if file > 8 or rank_low > 9:
        return None
    return square_index(file, 9 - rank_low)


def _read_records(raw: bytes, offset: int, count: int) -> list[_Record] | None:
    """读取并结构校验着法记录数组；不合法返回 ``None``。"""
    if count == 0 or count > _MAX_RECORDS:
        return None
    if offset > len(raw) or count * _RECORD_SIZE > len(raw) - offset:
        return None
    records: list[_Record] = []
    for index in range(count):
        at = offset + index * _RECORD_SIZE
        ply = raw[at] | (raw[at + 1] << 8)
        if ply == 0 or ply > _MAX_PLY:
            return None
        from_sq = _decode_move_square(raw[at + 2])
        to_sq = _decode_move_square(raw[at + 3])
        if from_sq is None or to_sq is None or from_sq == to_sq:
            return None
        records.append(_Record(ply=ply, from_sq=from_sq, to_sq=to_sq))
    if records[0].ply != 1:
        return None
    return records


def _first_child_line(records: list[_Record]) -> list[Move] | None:
    """按 ``lastAtDepth`` 父节点法还原变着树，取每层首子作为主线。"""
    last_at_depth = [-1] * (_MAX_PLY + 1)
    parent = [-1] * len(records)
    max_depth = 0
    for index, record in enumerate(records):
        depth = record.ply
        if depth > max_depth + 1:
            return None
        if depth > 1:
            if last_at_depth[depth - 1] < 0:
                return None
            parent[index] = last_at_depth[depth - 1]
        last_at_depth[depth] = index
        for deeper in range(depth + 1, max_depth + 1):
            last_at_depth[deeper] = -1
        max_depth = max(max_depth, depth)

    children: list[list[int]] = [[] for _ in records]
    roots: list[int] = []
    for index, parent_index in enumerate(parent):
        if parent_index < 0:
            roots.append(index)
        else:
            children[parent_index].append(index)
    if not roots:
        return None

    line: list[Move] = []
    node = roots[0]
    while True:
        record = records[node]
        line.append(Move(record.from_sq, record.to_sq))
        if not children[node]:
            return line
        node = children[node][0]


def _contiguous_line(records: list[_Record]) -> list[Move]:
    """按连续层数 1,2,3... 截取主线（变着树无法还原时的退化路径）。"""
    line: list[Move] = []
    depth = 0
    for record in records:
        if record.ply != depth + 1:
            break
        line.append(Move(record.from_sq, record.to_sq))
        depth += 1
    return line


def _main_line(records: list[_Record]) -> list[Move]:
    """优先首子链主线，失败时退化为连续层数前缀。"""
    line = _first_child_line(records)
    if line is None:
        return _contiguous_line(records)
    return line


def _start_fen(squares: list[int], side: int) -> str:
    """按指定先行方序列化起始局面 FEN。"""
    board = BoardState(squares=list(squares), side_to_move=side)
    board.recompute_zobrist()
    return serialize_fen(board)


def _is_legal_move(game: GameState, move: Move) -> bool:
    """判断着法是否合法；等价于 ``move in game.legal_moves()`` 但更快。

    只生成当前局面的伪合法着法做几何/占位匹配，再模拟该手检查走子方
    是否被将军（将帅照面由 ``is_in_check`` 覆盖）。
    """
    board = game.board
    # 吃将不是合法着法：若伪合法生成允许落到对方帅/将格，继续回放会因
    # 局面缺将触发规则层 ValueError，因此在此直接判非法。
    target_piece = board.squares[move.to_sq]
    if piece_type(target_piece) == RED_KING and piece_color(target_piece) == -board.side_to_move:
        return False
    for candidate in generate_pseudo_legal(board):
        if candidate.from_sq == move.from_sq and candidate.to_sq == move.to_sq:
            break
    else:
        return False
    mover = board.side_to_move
    undo = board.make_move_unchecked(move)
    try:
        if is_in_check(board, mover):
            return False
    finally:
        board.unmake_move_unchecked(move, undo)
    game.make_move(move)
    return True


def _validate_main_line(start_fen: str, line: list[Move]) -> GameState | None:
    """从起始局面逐手校验主线；全部合法时返回回放完成的 ``GameState``。"""
    game = GameState(fen=start_fen)
    for move in line:
        if not _is_legal_move(game, move):
            return None
    return game


def _read_metadata_strings(raw: bytes, start: int, stop: int) -> tuple[str, ...]:
    """读取标题后的长度前缀字符串序列（u32 len + GBK 文本）。

    CBL 变体在标题后先放一个 ``0/1`` 标记字，随后是若干 u32 长度前缀字符串；
    长度 ≤ 100 的可打印文本作为元数据返回，更长的说明串只跳过不收集，
    以便继续读取其后的场地、日期与棋手。遇到非法长度、非可打印字节或
    无法解码即停止（尾部的标记字节/时间戳等非字符串结构因此不会被吞入）。
    """
    offset = start
    if offset + 4 <= stop:
        marker = _read_u32(raw, offset)
        if marker in (0, 1):
            offset += 4
    texts: list[str] = []
    while offset + 4 <= stop:
        length = _read_u32(raw, offset)
        if length == 0:
            offset += 4
            continue
        if offset + 4 + length > stop:
            break
        payload = raw[offset + 4 : offset + 4 + length]
        if any(byte < 0x20 or byte == 0x7F for byte in payload):
            break
        try:
            text = payload.decode("gb18030").strip()
        except UnicodeDecodeError:
            break
        # 注释/说明类长串不进入元数据，但仍是长度前缀结构，需跳过以继续读取
        # 其后的场地、日期与棋手字段（参考文件实测存在 153 字节说明串）。
        if length <= _METADATA_MAX_LENGTH and text:
            texts.append(text)
        offset += 4 + length
    return tuple(texts)


def _match_date(text: str) -> str | None:
    """从文本中提取日期：``YYYY年M月[D日]``、``YYYY-M-D``、``YY-M-D``、
    ``YYYY.M.D`` 或 ``M/D/YYYY``（原样返回匹配文本）。"""
    for pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return match.group(0)
    return None


def _looks_like_player(text: str) -> bool:
    """粗判元数据字符串是否像棋手名（长度 2–4 且不含布局术语）。"""
    return 2 <= len(text) <= 4 and not any(word in text for word in _LAYOUT_WORDS)


def _extract_metadata(raw: bytes, start: int, stop: int) -> _Metadata:
    """从标题后字符串序列提取日期与棋手（第一个棋手为红方、第二个为黑方）。

    CBL 变体把场地、日期、红方、黑方依次放在长度前缀字符串中；找不到
    可定位日期的棋局，退化为“最后两个非日期字符串”（如 ``林兴荣`` 文件
    仅有赛事名与两位棋手）。
    """
    texts = _read_metadata_strings(raw, start, stop)
    date_matches: list[tuple[int, str]] = []
    for index, text in enumerate(texts):
        matched = _match_date(text)
        if matched is not None:
            date_matches.append((index, matched))

    date: str | None = date_matches[-1][1] if date_matches else None
    date_index = -1
    # 从后向前找“日期 + 两位棋手”的位置：注释串里也可能出现日期，
    # 例如“何顺安先和杨官璘（1950.6.12于香港）”，但其后紧跟的不是棋手。
    for index, matched in reversed(date_matches):
        following = texts[index + 1 :]
        if (
            len(following) >= 2
            and _match_date(following[0]) is None
            and _match_date(following[1]) is None
        ):
            date = matched
            date_index = index
            break

    red_player: str | None = None
    black_player: str | None = None
    if date_index >= 0 and date_index + 2 < len(texts):
        red_player = texts[date_index + 1]
        black_player = texts[date_index + 2]
    elif (
        len(texts) == 2
        and all(_match_date(text) is None for text in texts)
        and all(_looks_like_player(text) for text in texts)
    ):
        red_player, black_player = texts
    elif (
        len(texts) >= 3
        and _match_date(texts[-2]) is None
        and _match_date(texts[-1]) is None
        and _looks_like_player(texts[-2])
        and _looks_like_player(texts[-1])
    ):
        red_player, black_player = texts[-2], texts[-1]

    if red_player is None:
        # 合并写法：“何顺安 先和 李义庭”。
        for text in texts:
            match = re.match(r"(\S+)\s+(?:先和|先胜|先负)\s+(\S+)", text)
            if match is not None:
                red_player, black_player = match.group(1), match.group(2)
                break
    return _Metadata(
        date=date,
        red_player=red_player,
        black_player=black_player,
        texts=texts,
    )


def _scan_clean_result_line(text: str) -> str | None:
    """整行结果匹配：变着/评注行因无法整行命中而被排除。"""
    for line in text.splitlines():
        candidate = line.strip().strip("{}[]()（）【】").strip("。.！!")
        if not candidate:
            continue
        if re.search(r"红方?认(负|输)", candidate):
            return "0-1"
        if re.search(r"黑方?认(负|输)", candidate):
            return "1-0"
        match = _RESULT_LINE_RE.match(candidate)
        if match is not None:
            return normalize_result(match.group(1))
    return None


def _scan_title_result(title: str, metadata: _Metadata) -> str | None:
    """标题显式胜负语义：优先棋手姓名交叉核对，其次红/黑先胜与和棋。"""
    red, black = metadata.red_player, metadata.black_player
    if red and black:
        er, eb = re.escape(red), re.escape(black)
        patterns = (
            (rf"{er}\s*胜\s*{eb}", "1-0"),
            (rf"{eb}\s*胜\s*{er}", "0-1"),
            (rf"{er}\s*负\s*{eb}", "0-1"),
            (rf"{eb}\s*负\s*{er}", "1-0"),
            (rf"{er}\s*先胜\s*{eb}", "1-0"),
            (rf"{eb}\s*先胜\s*{er}", "0-1"),
            (rf"{er}\s*先负\s*{eb}", "0-1"),
            (rf"{eb}\s*先负\s*{er}", "1-0"),
            (rf"{er}\s*和\s*{eb}", "1/2-1/2"),
            (rf"{eb}\s*和\s*{er}", "1/2-1/2"),
            (rf"{er}\s*先和\s*{eb}", "1/2-1/2"),
            (rf"{eb}\s*先和\s*{er}", "1/2-1/2"),
        )
        for text in (title, *metadata.texts):
            for pattern, result in patterns:
                if re.search(pattern, text):
                    return result
    for text in (title, *metadata.texts):
        candidate = text.strip().strip("{}[]()（）【】").strip("。.！!")
        match = _RESULT_LINE_RE.match(candidate)
        if match is not None:
            return normalize_result(match.group(1))
    for token, result in (
        ("红方胜", "1-0"), ("红先胜", "1-0"), ("红先和", "1/2-1/2"), ("红胜", "1-0"),
        ("黑方胜", "0-1"), ("黑先胜", "0-1"), ("黑先和", "1/2-1/2"), ("黑胜", "0-1"),
        ("和棋", "1/2-1/2"), ("和局", "1/2-1/2"),
        ("红方认负", "0-1"), ("红方认输", "0-1"),
        ("黑方认负", "1-0"), ("黑方认输", "1-0"),
    ):
        if token in title:
            return result
    return None


def _determine_result(game: GameState, *, title: str, metadata: _Metadata, tail: str) -> str:
    """标题显式语义 → 将死终局 → 干净尾窗结果 → 未知 ``*``。"""
    result = _scan_title_result(title, metadata)
    if result is not None:
        return result
    if is_in_check(game.board):
        status = game.game_status()
        if status.reason == "checkmate":
            if status.result == GameResult.RED_WIN:
                return "1-0"
            if status.result == GameResult.BLACK_WIN:
                return "0-1"
    result = _scan_clean_result_line(tail)
    if result is not None:
        return result
    return "*"


def _find_next_game_block(raw: bytes, start: int, limit: int) -> int:
    """返回 ``start`` 之后首个有效棋局块（32 字节起始块 + 头部）的起点。"""
    end = min(len(raw), start + limit)
    for offset in range(start + _START_BLOCK_SIZE, end):
        if offset + 16 >= len(raw):
            break
        header = _detect_header(raw, offset)
        if header is None:
            continue
        title_offset, title_length = header
        if not _is_title(raw, title_offset, title_length):
            continue
        if _decode_start_board(raw[offset - _START_BLOCK_SIZE : offset]) is None:
            continue
        return offset - _START_BLOCK_SIZE
    return end


def _build_game_record(
    raw: bytes,
    *,
    title: str,
    title_end: int,
    record_offset: int,
    record_count: int,
    start_squares: list[int],
    file_path: str,
    source: str,
) -> GameRecord | None:
    """对单个候选棋局做主线回放与元数据/结果提取；非法候选返回 ``None``。"""
    records = _read_records(raw, record_offset, record_count)
    if records is None:
        return None
    line = _main_line(records)
    if not line:
        return None

    first_piece = start_squares[line[0].from_sq]
    first_side = RED if first_piece == EMPTY else piece_color(first_piece)
    game: GameState | None = None
    initial_fen = ""
    for side in (first_side, -first_side):
        initial_fen = _start_fen(start_squares, side)
        game = _validate_main_line(initial_fen, line)
        if game is not None:
            break
    if game is None:
        return None

    metadata = _extract_metadata(raw, title_end, record_offset)
    tail_start = record_offset + record_count * _RECORD_SIZE
    tail_end = _find_next_game_block(raw, tail_start, _RESULT_SEARCH_WINDOW)
    tail = raw[tail_start:tail_end].decode("gb18030", errors="ignore")
    result = _determine_result(game, title=title, metadata=metadata, tail=tail)
    moves = [move.iccs() for move in game.moves]
    return GameRecord(
        game_id=make_game_id(initial_fen, moves, result),
        source=source,
        format="cbl",
        file_path=file_path,
        initial_fen=initial_fen,
        moves=moves,
        result=result,
        red_player=metadata.red_player,
        black_player=metadata.black_player,
        event=title,
        date=metadata.date,
    )


def _scan_games(raw: bytes, *, file_path: str, source: str) -> list[GameRecord]:
    """扫描裸数据中的全部棋局；标题候选无法定位着法记录时前进 1 字节。"""
    games: list[GameRecord] = []
    raw_length = len(raw)
    offset = _START_BLOCK_SIZE
    while offset + 16 < raw_length:
        header = _detect_header(raw, offset)
        if header is None:
            offset += 1
            continue
        title_offset, title_length = header
        if not _is_title(raw, title_offset, title_length):
            offset += 1
            continue
        start_squares = _decode_start_board(raw[offset - _START_BLOCK_SIZE : offset])
        if start_squares is None:
            offset += 1
            continue
        title_end = title_offset + title_length
        if title_end >= raw_length:
            offset += 1
            continue
        title = raw[title_offset:title_end].decode("gb18030", errors="replace")

        search_end = min(raw_length, title_end + _RECORD_SEARCH_WINDOW)
        found = False
        for record_offset in range(title_end + 4, search_end):
            if record_offset + 16 >= search_end:
                break
            record_count = _read_u32(raw, record_offset - _RECORD_COUNT_OFFSET)
            record = _build_game_record(
                raw,
                title=title,
                title_end=title_end,
                record_offset=record_offset,
                record_count=record_count,
                start_squares=start_squares,
                file_path=file_path,
                source=source,
            )
            if record is None:
                continue
            games.append(record)
            offset = max(title_end, record_offset + record_count * _RECORD_SIZE)
            found = True
            break
        if not found:
            offset += 1

    if not games:
        raise CblParseError(f"{file_path}: 未识别到 CBL 棋局")
    return games
