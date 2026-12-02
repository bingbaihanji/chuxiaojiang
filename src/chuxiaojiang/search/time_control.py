"""按剩余时间、加秒与 movestogo 分配软/硬时限。

公式是保守的工程近似，不追求 Pikafish/Stockfish 的参数化程度；目标是
给迭代加深一个“本层之后是否还继续”的软时限，同时用硬时限兜底，避免
低时限下把整步预算耗光。参数校准属于后续棋力调优。
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MOVES_TO_GO = 40
MAX_MOVES_TO_GO = 50
MIN_MOVE_TIME_MS = 1


@dataclass(frozen=True)
class TimeBudget:
    """一步棋的时钟预算；remaining_ms 必填，其余为 0 表示未提供。"""

    remaining_ms: int
    increment_ms: int = 0
    moves_to_go: int = 0
    move_overhead_ms: int = 30

    def __post_init__(self) -> None:
        if self.remaining_ms <= 0:
            raise ValueError(f"remaining_ms 必须为正: {self.remaining_ms}")
        if self.increment_ms < 0:
            raise ValueError(f"increment_ms 不得为负: {self.increment_ms}")
        if self.moves_to_go < 0:
            raise ValueError(f"moves_to_go 不得为负: {self.moves_to_go}")
        if self.move_overhead_ms < 0:
            raise ValueError(f"move_overhead_ms 不得为负: {self.move_overhead_ms}")

    def allocate(self) -> tuple[int, int]:
        """返回 ``(soft_ms, hard_ms)``，均至少 1ms 且 soft <= hard。"""
        remaining = int(self.remaining_ms)
        usable = max(MIN_MOVE_TIME_MS, remaining - int(self.move_overhead_ms))
        horizon = self._horizon(remaining)
        target = usable / horizon
        if self.increment_ms > 0:
            target += float(self.increment_ms) * 0.8

        # 单步最多使用可用时间的 50%，为后续着法保留余量。
        soft = max(MIN_MOVE_TIME_MS, min(int(target), usable // 2))
        # 硬时限允许在复杂局面多思考，但不超过可用时间的 80%。
        hard = max(soft, min(int(usable * 0.8), soft * 4))
        return soft, hard

    def _horizon(self, remaining: int) -> int:
        if self.moves_to_go > 0:
            return max(1, min(self.moves_to_go, MAX_MOVES_TO_GO))
        if remaining < 1000:
            # 低时限下把“剩余 40 步”压缩到约 20 步，避免单步分配过小。
            return max(1, int(remaining / 20))
        return DEFAULT_MOVES_TO_GO
