"""Zobrist 直接映射置换表。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from chuxiaojiang.core.move import Move


class TTFlag(Enum):
    EXACT = "exact"
    LOWER = "lower"
    UPPER = "upper"


@dataclass(frozen=True, slots=True)
class TTEntry:
    key: int
    depth: int
    score: int
    flag: TTFlag
    best_move: Move | None


class TranspositionTable:
    """按 key % capacity 直接映射；同 key 深层覆盖浅层，撞 key 直接替换。"""

    def __init__(self, size_mb: int = 256, max_entries: int = 1_000_000) -> None:
        if size_mb <= 0:
            raise ValueError(f"置换表大小必须为正: {size_mb}")
        capacity = max(1024, min(max_entries, size_mb * 1024 * 1024 // 64))
        self._capacity = capacity
        self._entries: list[TTEntry | None] = [None] * capacity
        self.hits = 0
        self.stores = 0

    def probe(self, key: int) -> TTEntry | None:
        """命中同 key 条目返回，否则 None；计入命中统计。"""
        entry = self.peek(key)
        if entry is not None:
            self.hits += 1
        return entry

    def peek(self, key: int) -> TTEntry | None:
        """同 probe 但不计入命中；供 PV 提取等只读场景使用。"""
        entry = self._entries[key % self._capacity]
        if entry is not None and entry.key == key:
            return entry
        return None

    def store(
        self,
        key: int,
        depth: int,
        score: int,
        flag: TTFlag,
        best_move: Move | None,
    ) -> None:
        """写入条目；同 key 已有更深条目时保留旧条目。"""
        index = key % self._capacity
        existing = self._entries[index]
        if (
            existing is not None
            and existing.key == key
            and existing.depth > depth
        ):
            return
        self._entries[index] = TTEntry(key, depth, score, flag, best_move)
        self.stores += 1

    def clear(self) -> None:
        self._entries = [None] * self._capacity
        self.hits = 0
        self.stores = 0
