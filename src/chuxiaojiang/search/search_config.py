"""搜索配置：深度/时间/节点/置换表/静态搜索/Policy 排序/叶子评估。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

EVALUATION_BACKENDS = ("handcrafted", "network")


@dataclass(frozen=True)
class SearchConfig:
    """搜索限额与开关；time_limit_ms=None 表示不限制。

    ``soft_time_limit_ms`` 只控制迭代加深是否在完成当前深度后继续；
    ``time_limit_ms`` 是搜索内部必须遵守的硬时限。两者都为 None 时
    只有深度/节点限制。
    """

    max_depth: int = 6
    time_limit_ms: int | None = 3000
    soft_time_limit_ms: int | None = None
    max_nodes: int | None = None
    transposition_table_mb: int = 256
    quiescence: bool = True
    quiescence_max_depth: int = 4
    policy_ordering: bool = True
    evaluation_backend: str = "handcrafted"
    value_scale_cp: float = 1000.0
    aspiration_window_cp: int = 50
    aspiration_min_depth: int = 3
    full_root_scores: bool = False

    def __post_init__(self) -> None:
        if self.max_depth <= 0:
            raise ValueError(f"max_depth 必须为正: {self.max_depth}")
        if self.time_limit_ms is not None and self.time_limit_ms <= 0:
            raise ValueError(f"time_limit_ms 必须为正: {self.time_limit_ms}")
        if self.soft_time_limit_ms is not None and self.soft_time_limit_ms <= 0:
            raise ValueError(
                f"soft_time_limit_ms 必须为正: {self.soft_time_limit_ms}"
            )
        if (
            self.time_limit_ms is not None
            and self.soft_time_limit_ms is not None
            and self.soft_time_limit_ms > self.time_limit_ms
        ):
            raise ValueError("soft_time_limit_ms 不得超过 time_limit_ms")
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
        if self.evaluation_backend not in EVALUATION_BACKENDS:
            raise ValueError(
                f"未知 evaluation_backend={self.evaluation_backend!r}，"
                f"有效值: {EVALUATION_BACKENDS}"
            )
        if self.value_scale_cp <= 0.0:
            raise ValueError(f"value_scale_cp 必须为正: {self.value_scale_cp}")
        if self.aspiration_window_cp < 0:
            raise ValueError(
                f"aspiration_window_cp 不得为负: {self.aspiration_window_cp}"
            )
        if self.aspiration_min_depth < 1:
            raise ValueError(
                f"aspiration_min_depth 必须为正: {self.aspiration_min_depth}"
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
        soft_value = section.get("soft_time_limit_ms", cls.soft_time_limit_ms)
        soft_time_limit_ms = (
            None if soft_value in (None, 0) else int(soft_value)
        )
        if soft_time_limit_ms is not None and soft_time_limit_ms <= 0:
            raise ValueError(
                f"soft_time_limit_ms 必须为正: {soft_time_limit_ms}"
            )
        if (
            time_limit_ms is not None
            and soft_time_limit_ms is not None
            and soft_time_limit_ms > time_limit_ms
        ):
            raise ValueError("soft_time_limit_ms 不得超过 time_limit_ms")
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
            soft_time_limit_ms=soft_time_limit_ms,
            max_nodes=max_nodes,
            transposition_table_mb=table_mb,
            quiescence=bool(section.get("quiescence", cls.quiescence)),
            quiescence_max_depth=quiescence_depth,
            policy_ordering=bool(section.get("policy_ordering", cls.policy_ordering)),
            evaluation_backend=str(
                section.get("evaluation_backend", cls.evaluation_backend)
            ),
            value_scale_cp=float(section.get("value_scale_cp", cls.value_scale_cp)),
            aspiration_window_cp=int(
                section.get("aspiration_window_cp", cls.aspiration_window_cp)
            ),
            aspiration_min_depth=int(
                section.get("aspiration_min_depth", cls.aspiration_min_depth)
            ),
            full_root_scores=bool(
                section.get("full_root_scores", cls.full_root_scores)
            ),
        )
