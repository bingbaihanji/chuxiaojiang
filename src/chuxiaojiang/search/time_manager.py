"""搜索时间/节点限额。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field


class SearchAbort(Exception):  # noqa: N818
    """搜索达到时间、节点或停止请求，调用方应回退到上一完整深度。"""


@dataclass
class TimeManager:
    """按单调时钟、节点数与外部停止请求限制搜索；tick() 超限抛 SearchAbort。"""

    time_limit_ms: float | None
    max_nodes: int | None = None
    start: float = field(default_factory=time.perf_counter)
    nodes: int = 0
    should_stop: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        if self.time_limit_ms is not None and self.time_limit_ms <= 0:
            raise ValueError(f"time_limit_ms 必须为正: {self.time_limit_ms}")
        if self.max_nodes is not None and self.max_nodes < 0:
            raise ValueError(f"max_nodes 不得为负: {self.max_nodes}")

    def tick(self) -> None:
        """记录一个节点并检查停止请求、节点与时间限额。"""
        if self.should_stop is not None and self.should_stop():
            raise SearchAbort
        self.nodes += 1
        if self.max_nodes is not None and self.nodes > self.max_nodes:
            raise SearchAbort
        if self.time_limit_ms is not None and self.elapsed_ms() >= self.time_limit_ms:
            raise SearchAbort

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000.0

    @property
    def stopped(self) -> bool:
        """不抛出异常地查询是否已被外部停止或已超限。"""
        if self.should_stop is not None and self.should_stop():
            return True
        if self.max_nodes is not None and self.nodes > self.max_nodes:
            return True
        return self.time_limit_ms is not None and self.elapsed_ms() >= self.time_limit_ms
