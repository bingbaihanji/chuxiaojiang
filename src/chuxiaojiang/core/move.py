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
