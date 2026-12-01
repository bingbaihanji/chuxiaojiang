"""PGN（中文纵线记谱）解析器。

``data/chessmanual/联网/`` 下的 PGN 为 chineseChess 客户端导出格式：GB18030
编码的 ``[Key "Value"]`` 标签头 + 空白分隔的中文纵线记谱（如
``炮二平五 马２进３``）。注释使用 ``{...}``，结果既可能出现在
``[Result "..."]`` 标签，也可能只以尾部 ``{红胜}/{黑胜}/{和棋}`` 注释给出。

解析流程：标签 → 起始局面（缺省 ``START_FEN``）→ 逐手调用
``notation.chinese_notation.parse_chinese_move`` 并在 ``GameState`` 上回放 →
``GameRecord``。解析器自身不实现规则/坐标换算。
"""

from __future__ import annotations

import re
from pathlib import Path

from chuxiaojiang.core.fen import START_FEN, parse_fen, serialize_fen
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.data.game_record import GameRecord, make_game_id, normalize_result
from chuxiaojiang.notation.chinese_notation import parse_chinese_move

__all__ = ["PgnParseError", "parse_pgn_bytes", "parse_pgn_file"]

_TAG_RE = re.compile(r'^\s*\[([A-Za-z0-9_]+)\s+"(.*)"\]\s*$')
_COMMENT_RE = re.compile(r"\{([^{}]*)\}", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r";[^\n]*")
_ROUND_NUMBER_RE = re.compile(r"\d+\s*\.(?:\s*\.\s*\.)?")
_RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
_KNOWN_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})
_TRAILING_RESULT_KEYWORDS = ("红胜", "黑胜", "和棋")


class PgnParseError(ValueError):
    """PGN 解析失败（编码、标签、记谱或着法非法）；消息含文件路径与手数。"""


def _decode_pgn(data: bytes, file_path: str) -> str:
    """优先 UTF-8，失败回退 GB18030；两种编码均失败时抛出 ``PgnParseError``。"""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise PgnParseError(
                f"PGN 编码无法识别（UTF-8/GB18030 均失败）: {file_path}（{exc}）"
            ) from exc
    return text.removeprefix("﻿")


def _split_games(text: str) -> list[tuple[dict[str, str], str]]:
    """按 ``[Key "Value"]`` 标签块切分对局，返回 ``[(标签, 着法文本), ...]``。"""
    games: list[tuple[dict[str, str], str]] = []
    tags: dict[str, str] = {}
    movetext_lines: list[str] = []
    has_movetext = False

    def flush() -> None:
        nonlocal tags, movetext_lines, has_movetext
        if tags or movetext_lines:
            games.append((tags, "\n".join(movetext_lines)))
        tags = {}
        movetext_lines = []
        has_movetext = False

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _TAG_RE.match(stripped)
        if match:
            if has_movetext:
                # 上一局的着法段已结束，新标签块开启下一局。
                flush()
            tags[match.group(1)] = match.group(2)
            continue
        movetext_lines.append(line)
        has_movetext = True
    flush()
    return games


def _tag_or_none(tags: dict[str, str], key: str) -> str | None:
    """取标签值并去空白，缺失或空串返回 ``None``。"""
    value = tags.get(key, "").strip()
    return value or None


def _initial_fen(tags: dict[str, str], file_path: str) -> str:
    """返回起始局面 FEN；无 ``[FEN]`` 标签时使用标准起始局面。"""
    fen_tag = tags.get("FEN", "").strip()
    if not fen_tag:
        return START_FEN
    try:
        return serialize_fen(parse_fen(fen_tag))
    except ValueError as exc:
        raise PgnParseError(f"PGN [FEN] 标签非法: {file_path}（{exc}）") from exc


def _trailing_result(comments: list[str]) -> str | None:
    """从尾部注释中提取结果关键词；未命中返回 ``None``。"""
    for comment in reversed(comments):
        for keyword in _TRAILING_RESULT_KEYWORDS:
            if keyword in comment:
                return keyword
    return None


def _resolve_result(tags: dict[str, str], comments: list[str], file_path: str) -> str:
    """``[Result]`` 标签优先；标签缺失或无法给出胜负时回退尾部注释。"""
    tag_value = tags.get("Result", "").strip()
    tag_result = normalize_result(tag_value) if tag_value else "*"
    if tag_result in _KNOWN_RESULTS:
        return tag_result

    comment_keyword = _trailing_result(comments)
    if comment_keyword is not None:
        comment_result = normalize_result(comment_keyword)
        if comment_result in _KNOWN_RESULTS:
            return comment_result
    if tag_result not in _KNOWN_RESULTS | {"*"}:
        raise PgnParseError(f"PGN [Result] 标签无法规范化: {file_path}（{tag_value!r}）")
    return tag_result


def _parse_game(
    tags: dict[str, str],
    movetext: str,
    *,
    file_path: str,
    source: str,
    game_index: int,
) -> GameRecord:
    """解析单局标签与着法文本，返回已回放校验的 ``GameRecord``。"""
    initial_fen = _initial_fen(tags, file_path)
    comments = _COMMENT_RE.findall(movetext)
    clean = _LINE_COMMENT_RE.sub(" ", movetext)
    clean = _COMMENT_RE.sub(" ", clean)
    clean = _ROUND_NUMBER_RE.sub(" ", clean)

    game = GameState(initial_fen)
    moves: list[str] = []
    for token in clean.split():
        if token in _RESULT_TOKENS:
            continue
        ply_number = len(moves) + 1
        try:
            move = parse_chinese_move(game.board, game.board.side_to_move, token)
        except ValueError as exc:
            raise PgnParseError(
                f"{file_path} 第 {game_index} 局第 {ply_number} 手记谱非法: "
                f"{token!r}（{exc}）"
            ) from exc
        if not game.is_legal(move):
            raise PgnParseError(
                f"{file_path} 第 {game_index} 局第 {ply_number} 手不是合法着法: "
                f"{token!r} → {move.iccs()}"
            )
        game.make_move(move)
        moves.append(move.iccs())

    if not moves:
        raise PgnParseError(f"{file_path} 第 {game_index} 局未找到任何着法")

    result = _resolve_result(tags, comments, file_path)
    return GameRecord(
        game_id=make_game_id(initial_fen, moves, result),
        source=source,
        format="pgn",
        file_path=file_path,
        initial_fen=initial_fen,
        moves=moves,
        result=result,
        red_player=_tag_or_none(tags, "Red"),
        black_player=_tag_or_none(tags, "Black"),
        event=_tag_or_none(tags, "Event") or _tag_or_none(tags, "Game"),
        date=_tag_or_none(tags, "Date"),
    )


def parse_pgn_bytes(data: bytes, *, file_path: str, source: str) -> list[GameRecord]:
    """解析 PGN 文件字节内容；单文件可含多局（按标签块切分）。

    Args:
        data: PGN 原始字节（UTF-8 或 GB18030）。
        file_path: 用于错误消息与 ``GameRecord.file_path`` 的相对路径。
        source: 顶层来源目录名（联网 PGN 为 ``"联网"``）。

    Raises:
        PgnParseError: 编码无法识别、无对局、起始 FEN 非法、记谱不合法等。
    """
    text = _decode_pgn(data, file_path)
    groups = _split_games(text)
    if not groups:
        raise PgnParseError(f"PGN 文件不含任何对局: {file_path}")
    return [
        _parse_game(
            tags, movetext, file_path=file_path, source=source, game_index=index
        )
        for index, (tags, movetext) in enumerate(groups, start=1)
    ]


def parse_pgn_file(path: Path, *, root: Path, source: str) -> list[GameRecord]:
    """读取并解析磁盘上的 PGN 文件；``file_path`` 取相对 ``root`` 的 POSIX 路径。"""
    path = Path(path)
    data = path.read_bytes()
    try:
        relative_path = path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        relative_path = path.name
    return parse_pgn_bytes(data, file_path=relative_path, source=source)
