"""ICCS/UCCI 坐标与内部一维索引的唯一转换入口。

坐标约定：

- 文件 file 0–8 ↔ 字符 ``a``–``i``（红方视角从左到右）；
- 行 rank 0–9（红方底线为 0，黑方底线为 9）；
- 内部索引 ``index = rank * 9 + file``（0 为 ``a0``，89 为 ``i9``）；
- 180° 镜像等价于 file → 8 - file、rank → 9 - rank，即 ``mirror_index(i) = 89 - i``。

全项目坐标转换必须经由本模块，禁止在其他位置自行转换。
"""

BOARD_FILES = 9
BOARD_RANKS = 10
BOARD_SIZE = BOARD_FILES * BOARD_RANKS

_FILE_CHARS = "abcdefghi"
_RANK_CHARS = "0123456789"

__all__ = [
    "BOARD_FILES",
    "BOARD_RANKS",
    "BOARD_SIZE",
    "iccs_move",
    "iccs_to_index",
    "index_to_iccs",
    "mirror_iccs_move",
    "mirror_index",
    "parse_iccs_move",
    "square_file",
    "square_index",
    "square_rank",
]


def _require_valid_index(index: int) -> int:
    """校验内部索引在棋盘范围内，否则抛出包含原始值的 ValueError。"""
    if not 0 <= index < BOARD_SIZE:
        raise ValueError(f"内部索引越界: {index!r}（有效范围 0..{BOARD_SIZE - 1}）")
    return index


def square_index(file: int, rank: int) -> int:
    """由文件坐标与行坐标得到内部一维索引。"""
    if not 0 <= file < BOARD_FILES:
        raise ValueError(f"文件坐标越界: file={file!r}（有效范围 0..{BOARD_FILES - 1}）")
    if not 0 <= rank < BOARD_RANKS:
        raise ValueError(f"行坐标越界: rank={rank!r}（有效范围 0..{BOARD_RANKS - 1}）")
    return rank * BOARD_FILES + file


def square_file(index: int) -> int:
    """由内部一维索引得到文件坐标（0–8）。"""
    return _require_valid_index(index) % BOARD_FILES


def square_rank(index: int) -> int:
    """由内部一维索引得到行坐标（0–9）。"""
    return _require_valid_index(index) // BOARD_FILES


def index_to_iccs(index: int) -> str:
    """内部一维索引转 2 字符 ICCS 坐标（如 ``h2``）。"""
    index = _require_valid_index(index)
    return _FILE_CHARS[square_file(index)] + _RANK_CHARS[square_rank(index)]


def iccs_to_index(text: str) -> int:
    """2 字符 ICCS 坐标转内部一维索引（如 ``h2`` → 25）。"""
    if not isinstance(text, str):
        raise ValueError(f"无效 ICCS 坐标: {text!r}（须为字符串）")
    if len(text) != 2:
        raise ValueError(f"无效 ICCS 坐标: {text!r}（须为 2 个字符）")
    file_char, rank_char = text
    if file_char not in _FILE_CHARS:
        raise ValueError(f"无效 ICCS 坐标: {text!r}（文件字符须为 a–i）")
    if rank_char not in _RANK_CHARS:
        raise ValueError(f"无效 ICCS 坐标: {text!r}（行字符须为 0–9）")
    return square_index(_FILE_CHARS.index(file_char), int(rank_char))


def iccs_move(from_sq: int, to_sq: int) -> str:
    """由起止内部索引生成 4 字符 ICCS 着法字符串（如 ``h2e2``）。"""
    return index_to_iccs(from_sq) + index_to_iccs(to_sq)


def parse_iccs_move(text: str) -> tuple[int, int]:
    """解析 4 字符 ICCS 着法字符串，返回 ``(from_sq, to_sq)``。"""
    if not isinstance(text, str):
        raise ValueError(f"无效 ICCS 着法: {text!r}（须为字符串）")
    if len(text) != 4:
        raise ValueError(f"无效 ICCS 着法: {text!r}（须为 4 个字符）")
    try:
        from_sq = iccs_to_index(text[:2])
        to_sq = iccs_to_index(text[2:])
    except ValueError as exc:
        raise ValueError(f"无效 ICCS 着法: {text!r}（{exc}）") from None
    return from_sq, to_sq


def mirror_index(index: int) -> int:
    """返回 180° 镜像后的内部索引（file → 8 - file、rank → 9 - rank）。"""
    return BOARD_SIZE - 1 - _require_valid_index(index)


def mirror_iccs_move(text: str) -> str:
    """返回 180° 镜像后的 4 字符 ICCS 着法字符串。"""
    from_sq, to_sq = parse_iccs_move(text)
    return iccs_move(mirror_index(from_sq), mirror_index(to_sq))
