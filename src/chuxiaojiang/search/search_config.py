"""搜索配置：深度/时间/节点/置换表/静态搜索/Policy 排序。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SearchConfig:
    """搜索限额与开关；time_limit_ms=None 表示不限制。"""

    max_depth: int = 6
    time_limit_ms: int | None = 3000
    max_nodes: int | None = None
    transposition_table_mb: int = 256
    quiescence: bool = True
    quiescence_max_depth: int = 4
    policy_ordering: bool = True

    def __post_init__(self) -> None:
        if self.max_depth <= 0:
            raise ValueError(f"max_depth 必须为正: {self.max_depth}")
        if self.time_limit_ms is not None and self.time_limit_ms <= 0:
            raise ValueError(f"time_limit_ms 必须为正: {self.time_limit_ms}")
        if self.max_nodes is not None and self.max_nodes < 0:
            raise ValueError(f"max_nodes 不得为负: {self.max_nodes}")
        if self.max_nodes == 0:
            # 与 YAML 语义一致：0 表示不限节点。
            object.__setattr__(self, "max_nodes", None)
        if self.transposition_table_mb <= 0:
            raise ValueError(
                f"transposition_table_mb 必须为正: {self.transposition_table_mb}"
            )
        if self.quiescence_max_depth < 0:
            raise ValueError(
                f"quiescence_max_depth 不得为负: {self.quiescence_max_depth}"
            )

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any]) -> SearchConfig:
        """从 configs/search.yaml 的 search 段构造并校验。"""
        if not isinstance(section, Mapping):
            raise ValueError("search 配置段必须为映射")
        max_depth = int(section.get("max_depth", cls.max_depth))
        if max_depth <= 0:
            raise ValueError(f"max_depth 必须为正: {max_depth}")
        time_value = section.get("time_limit_ms", cls.time_limit_ms)
        time_limit_ms = None if time_value is None else int(time_value)
        if time_limit_ms is not None and time_limit_ms <= 0:
            raise ValueError(f"time_limit_ms 必须为正: {time_limit_ms}")
        nodes_value = int(section.get("max_nodes", 0))
        if nodes_value < 0:
            raise ValueError(f"max_nodes 不得为负: {nodes_value}")
        max_nodes = None if nodes_value == 0 else nodes_value
        table_mb = int(section.get("transposition_table_mb", cls.transposition_table_mb))
        if table_mb <= 0:
            raise ValueError(f"transposition_table_mb 必须为正: {table_mb}")
        quiescence_depth = int(
            section.get("quiescence_max_depth", cls.quiescence_max_depth)
        )
        if quiescence_depth < 0:
            raise ValueError(f"quiescence_max_depth 不得为负: {quiescence_depth}")
        return cls(
            max_depth=max_depth,
            time_limit_ms=time_limit_ms,
            max_nodes=max_nodes,
            transposition_table_mb=table_mb,
            quiescence=bool(section.get("quiescence", cls.quiescence)),
            quiescence_max_depth=quiescence_depth,
            policy_ordering=bool(section.get("policy_ordering", cls.policy_ordering)),
        )
