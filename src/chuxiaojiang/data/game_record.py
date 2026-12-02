"""对局记录 GameRecord 与来源分层、结果规范化、稳定 game_id 生成。

本模块是解析器与校验/数据集阶段之间的唯一数据契约：解析器（CBL/PGN）
只产出 ``GameRecord``，下游统一消费 ``GameRecord``，不感知原始格式。
"""

import hashlib
import re
from dataclasses import dataclass

TIER_A_SOURCES = {"专辑", "赛事", "五羊杯", "联网"}
TIER_B_SOURCES = {"专著", "古谱", "残局", "开局", "其他"}

_FULLWIDTH_TRANSLATION = str.maketrans("０１２３４５６７８９－／＊", "0123456789-/*")
# 结果 token 与其规范化值的单一来源；构造正则时按长度倒序，避免前缀干扰。
_RESULT_TOKENS = {
    "1-0": "1-0",
    "0-1": "0-1",
    "1/2-1/2": "1/2-1/2",
}
_RESULT_TOKEN_PATTERN = "|".join(
    re.escape(token) for token in sorted(_RESULT_TOKENS, key=len, reverse=True)
)
# 前后数字边界防止把日期/编号片段误判为结果（如 2020-1-1、10-1、第1/2局）。
_RESULT_TOKEN_RE = re.compile(rf"(?<![0-9])({_RESULT_TOKEN_PATTERN})(?![0-9])")
_KEYWORD_RESULTS = (
    ("红方胜", "1-0"),
    ("黑方胜", "0-1"),
    ("红先胜", "1-0"),
    ("黑先胜", "0-1"),
    ("红胜", "1-0"),
    ("黑胜", "0-1"),
    ("和棋", "1/2-1/2"),
    ("和局", "1/2-1/2"),
)
_GAME_ID_HEX_LENGTH = 20


@dataclass(slots=True)
class GameRecord:
    """一盘待校验/待训练的对局；``moves`` 为 ICCS 4 字符串、``result`` 已规范化。"""

    game_id: str
    source: str  # 顶层目录名：专辑/赛事/五羊杯/联网/古谱/专著/残局/开局/其他
    format: str  # "cbl" / "pgn"
    file_path: str  # 相对 data/chessmanual 的 POSIX 路径
    initial_fen: str
    moves: list[str]
    result: str  # "1-0" / "0-1" / "1/2-1/2" / "*"
    red_player: str | None = None
    black_player: str | None = None
    event: str | None = None
    date: str | None = None


def tier_of(source: str) -> str:
    """来源目录 → 数据分层：A 真实对弈（value 可信）、B 教学/排局；未知抛 ValueError。"""
    if source in TIER_A_SOURCES:
        return "A"
    if source in TIER_B_SOURCES:
        return "B"
    raise ValueError(
        f"未知数据来源: {source!r}；有效来源: {sorted(TIER_A_SOURCES | TIER_B_SOURCES)}"
    )


def normalize_result(text: str) -> str:
    """把结果标签/中文胜负注释规范化为 ``1-0``/``0-1``/``1/2-1/2``/``*``。

    支持 ``1-0``、``0-1``、``1/2-1/2``、``*`` 等标签，以及
    ``红胜``/``黑胜``/``和棋``/``和局``/``红方胜``/``黑方胜``/``红先胜``/
    ``黑先胜`` 等注释（允许夹杂标点、空白与全角数字/符号）。无法识别的
    内容一律返回未知 ``"*"``。
    """
    if not isinstance(text, str):
        raise ValueError(f"结果文本须为字符串: {text!r}")
    normalized = text.translate(_FULLWIDTH_TRANSLATION).strip()
    if normalized in ("", "*"):
        return "*"

    match = _RESULT_TOKEN_RE.search(normalized)
    if match is not None:
        return _RESULT_TOKENS[match.group(1)]

    for keyword, result in _KEYWORD_RESULTS:
        if keyword in normalized:
            return result
    return "*"


def make_game_id(initial_fen: str, moves: list[str], result: str) -> str:
    """按内容生成稳定 20 字符 id。

    同内容且同结果跨来源得到同一 id；去重另用忽略 result 的内容键。
    """
    payload = "\n".join((initial_fen, " ".join(moves), result))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:_GAME_ID_HEX_LENGTH]
