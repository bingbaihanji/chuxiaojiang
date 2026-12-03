"""象棋着法对象（内部一维索引表示）与 ICCS 字符串转换。"""

from dataclasses import dataclass

from chuxiaojiang.notation.iccs import BOARD_SIZE, iccs_move, parse_iccs_move


@dataclass(frozen=True, slots=True)
class Move:
    """一步着法，以内部一维索引（0..89）表示。"""

    from_sq: int
    to_sq: int

    def __post_init__(self) -> None:
        if not 0 <= self.from_sq < BOARD_SIZE:
            raise ValueError(f"着法起点越界: {self.from_sq!r}（有效范围 0..{BOARD_SIZE - 1}）")
        if not 0 <= self.to_sq < BOARD_SIZE:
            raise ValueError(f"着法终点越界: {self.to_sq!r}（有效范围 0..{BOARD_SIZE - 1}）")
        if self.from_sq == self.to_sq:
            raise ValueError(f"着法起点与终点相同: {self.from_sq!r}")

    def iccs(self) -> str:
        """输出 4 字符 ICCS 着法字符串（如 ``h2e2``）。"""
        return iccs_move(self.from_sq, self.to_sq)

    @classmethod
    def from_iccs(cls, text: str) -> "Move":
        """由 4 字符 ICCS 着法字符串构造。"""
        from_sq, to_sq = parse_iccs_move(text)
        return cls(from_sq, to_sq)


def _build_move_cache() -> tuple[tuple[Move | None, ...], ...]:
    """预构造全部合法坐标组合的不可变 Move，供搜索热路径复用。"""
    return tuple(
        tuple(
            Move(from_sq, to_sq) if from_sq != to_sq else None
            for to_sq in range(BOARD_SIZE)
        )
        for from_sq in range(BOARD_SIZE)
    )


_MOVE_CACHE = _build_move_cache()


def cached_move(from_sq: int, to_sq: int) -> Move:
    """返回共享的 ``Move`` 实例，避免着法生成时重复构造与校验。"""
    move = _MOVE_CACHE[from_sq][to_sq]
    if move is None:
        raise ValueError(f"非法着法坐标: from_sq={from_sq!r}, to_sq={to_sq!r}")
    return move
