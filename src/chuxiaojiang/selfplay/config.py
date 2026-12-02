"""自对弈配置：对局限额、目标类型与数据写入参数。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from chuxiaojiang.search.search_config import EVALUATION_BACKENDS

TARGET_MODES = ("best_move", "search_score_soft")


@dataclass(frozen=True)
class SelfPlayConfig:
    """自对弈一期的生成配置；``enabled`` 仅由入口检查。"""

    enabled: bool = False
    games_per_iteration: int = 100
    replay_buffer_size: int = 1_000_000
    temperature_threshold: int = 30
    random_opening_plies: int = 0
    max_plies: int = 120
    time_limit_ms: int = 50
    max_depth: int = 8
    transposition_table_mb: int = 32
    quiescence: bool = True
    quiescence_max_depth: int = 2
    policy_ordering: bool = True
    evaluation_backend: str = "handcrafted"
    mirror_augmentation: bool = False
    target_mode: str = "best_move"
    target_temperature_cp: float = 100.0
    log_moves: bool = True
    validation_fraction: float = 0.1
    max_samples_per_shard: int = 50_000

    def __post_init__(self) -> None:
        if self.games_per_iteration <= 0:
            raise ValueError(f"games_per_iteration 必须为正: {self.games_per_iteration}")
        if self.replay_buffer_size <= 0:
            raise ValueError(f"replay_buffer_size 必须为正: {self.replay_buffer_size}")
        if self.temperature_threshold < 0:
            raise ValueError(
                f"temperature_threshold 不得为负: {self.temperature_threshold}"
            )
        if self.random_opening_plies < 0:
            raise ValueError(
                f"random_opening_plies 不得为负: {self.random_opening_plies}"
            )
        if self.max_plies <= 0:
            raise ValueError(f"max_plies 必须为正: {self.max_plies}")
        if self.time_limit_ms <= 0:
            raise ValueError(f"time_limit_ms 必须为正: {self.time_limit_ms}")
        if self.max_depth <= 0:
            raise ValueError(f"max_depth 必须为正: {self.max_depth}")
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
        if self.target_mode not in TARGET_MODES:
            raise ValueError(
                f"未知 target_mode={self.target_mode!r}，有效值: {TARGET_MODES}"
            )
        if self.target_temperature_cp <= 0.0:
            raise ValueError(
                f"target_temperature_cp 必须为正: {self.target_temperature_cp}"
            )
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError(
                f"validation_fraction 必须在 (0,1) 内: {self.validation_fraction}"
            )
        if self.max_samples_per_shard <= 0:
            raise ValueError(
                f"max_samples_per_shard 必须为正: {self.max_samples_per_shard}"
            )

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any]) -> SelfPlayConfig:
        """从 ``configs/selfplay.yaml`` 的 selfplay 段构造并校验。"""
        if not isinstance(section, Mapping):
            raise ValueError("selfplay 配置段必须为映射")
        defaults = cls()
        return cls(
            enabled=bool(section.get("enabled", defaults.enabled)),
            games_per_iteration=int(
                section.get("games_per_iteration", defaults.games_per_iteration)
            ),
            replay_buffer_size=int(
                section.get("replay_buffer_size", defaults.replay_buffer_size)
            ),
            temperature_threshold=int(
                section.get("temperature_threshold", defaults.temperature_threshold)
            ),
            random_opening_plies=int(
                section.get("random_opening_plies", defaults.random_opening_plies)
            ),
            max_plies=int(section.get("max_plies", defaults.max_plies)),
            time_limit_ms=int(section.get("time_limit_ms", defaults.time_limit_ms)),
            max_depth=int(section.get("max_depth", defaults.max_depth)),
            transposition_table_mb=int(
                section.get("transposition_table_mb", defaults.transposition_table_mb)
            ),
            quiescence=bool(section.get("quiescence", defaults.quiescence)),
            quiescence_max_depth=int(
                section.get("quiescence_max_depth", defaults.quiescence_max_depth)
            ),
            policy_ordering=bool(
                section.get("policy_ordering", defaults.policy_ordering)
            ),
            evaluation_backend=str(
                section.get("evaluation_backend", defaults.evaluation_backend)
            ),
            mirror_augmentation=bool(
                section.get("mirror_augmentation", defaults.mirror_augmentation)
            ),
            target_mode=str(section.get("target_mode", defaults.target_mode)),
            target_temperature_cp=float(
                section.get("target_temperature_cp", defaults.target_temperature_cp)
            ),
            log_moves=bool(section.get("log_moves", defaults.log_moves)),
            validation_fraction=float(
                section.get("validation_fraction", defaults.validation_fraction)
            ),
            max_samples_per_shard=int(
                section.get("max_samples_per_shard", defaults.max_samples_per_shard)
            ),
        )
