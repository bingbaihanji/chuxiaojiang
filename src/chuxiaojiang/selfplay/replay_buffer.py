"""自对弈样本与按样本数上限回放的缓冲池。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from chuxiaojiang.codec.feature_codec import BOARD_H, BOARD_W, NUM_CHANNELS

TARGET_DTYPE = np.float16


@dataclass(frozen=True)
class SelfPlaySample:
    """一条搜索增强样本；features 为未含 15/16 通道的 19×10×9 uint8 平面。

    ``policy_target`` 为 None 表示最佳着法硬目标（训练使用 ``action_id``），
    否则为 2086 维搜索分数软目标（所有元素非负且和为 1）。
    """

    features: NDArray[np.uint8]
    action_id: int
    policy_target: NDArray[np.float32] | None
    value_target: float
    value_valid: int
    halfmove: int
    in_check: int
    tier: int
    game_id: str
    ply: int
    side_to_move: int
    model_version: str
    search_config_version: str

    def __post_init__(self) -> None:
        if self.features.shape != (NUM_CHANNELS, BOARD_H, BOARD_W):
            raise ValueError(
                "features 形状应为 "
                f"({NUM_CHANNELS},{BOARD_H},{BOARD_W})，实际为 {self.features.shape}"
            )
        if self.action_id < 0:
            raise ValueError(f"action_id 不得为负: {self.action_id}")
        if self.policy_target is not None:
            if self.policy_target.ndim != 1:
                raise ValueError("policy_target 必须为一维数组")
            if bool((self.policy_target < 0.0).any()):
                raise ValueError("policy_target 含负值")
            total = float(self.policy_target.sum())
            if not abs(total - 1.0) <= 1e-3:
                raise ValueError(f"policy_target 和应为 1，实际为 {total}")
        if not -1.0 <= self.value_target <= 1.0:
            raise ValueError(f"value_target 越界: {self.value_target}")
        if self.value_valid not in (0, 1):
            raise ValueError(f"value_valid 必须为 0/1: {self.value_valid}")
        if self.halfmove < 0:
            raise ValueError(f"halfmove 不得为负: {self.halfmove}")
        if self.in_check not in (0, 1):
            raise ValueError(f"in_check 必须为 0/1: {self.in_check}")
        if self.tier not in (0, 1):
            raise ValueError(f"tier 必须为 0/1: {self.tier}")
        if self.ply < 0:
            raise ValueError(f"ply 不得为负: {self.ply}")
        if self.side_to_move not in (-1, 1):
            raise ValueError(f"side_to_move 必须为 ±1: {self.side_to_move}")


@dataclass(frozen=True)
class _BufferedGame:
    game_id: str
    split: str
    samples: tuple[SelfPlaySample, ...]
    result: str
    moves: tuple[str, ...]


class ReplayBuffer:
    """只保留最近游戏的样本；达到 ``max_samples`` 时丢弃最旧整局。"""

    def __init__(self, max_samples: int) -> None:
        if max_samples <= 0:
            raise ValueError(f"max_samples 必须为正: {max_samples}")
        self.max_samples = int(max_samples)
        self._games: list[_BufferedGame] = []
        self._sample_count = 0

    @property
    def game_count(self) -> int:
        return len(self._games)

    @property
    def sample_count(self) -> int:
        return self._sample_count

    def add_game(
        self,
        game_id: str,
        split: str,
        samples: tuple[SelfPlaySample, ...],
        *,
        result: str,
        moves: tuple[str, ...],
    ) -> None:
        """追加一局并执行容量淘汰；空对局不会被加入。"""
        if not game_id:
            raise ValueError("game_id 不能为空")
        if split not in ("train", "validation", "test"):
            raise ValueError(f"未知 split: {split!r}")
        if not samples:
            return
        self._games.append(_BufferedGame(game_id, split, samples, result, moves))
        self._sample_count += len(samples)
        while self._sample_count > self.max_samples and len(self._games) > 1:
            removed = self._games.pop(0)
            self._sample_count -= len(removed.samples)

    def snapshot(self) -> tuple[_BufferedGame, ...]:
        """返回当前保留的游戏快照；调用方不得修改其中的 dataclass。"""
        return tuple(self._games)

    def clear(self) -> None:
        self._games.clear()
        self._sample_count = 0
