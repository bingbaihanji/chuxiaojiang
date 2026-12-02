"""网络叶子评估：把 Evaluator 的 value 适配成搜索可用的整数分值。

搜索会以同一局面多次到达叶子（置换、重复搜索、静态搜索），而 ResNet 单次
前向远慢于手工评估。这里用一个小型 LRU 静态评估缓存复用结果；缓存键包含
半回合计数与上一步起点/终点，因为特征编码会读取这两类历史信息。
"""

from __future__ import annotations

import math
from collections import OrderedDict

from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.network.evaluator import Evaluator

DEFAULT_CACHE_ENTRIES = 100_000
DEFAULT_VALUE_SCALE_CP = 1000.0


class NetworkLeafEvaluator:
    """把 ``Evaluator.evaluate_value`` 转成当前走子方视角的厘兵分。"""

    def __init__(
        self,
        evaluator: Evaluator,
        *,
        value_scale_cp: float = DEFAULT_VALUE_SCALE_CP,
        cache_entries: int = DEFAULT_CACHE_ENTRIES,
        feature_codec: FeatureCodec | None = None,
    ) -> None:
        if evaluator is None:
            raise ValueError("网络叶子评估需要 Evaluator")
        if value_scale_cp <= 0.0:
            raise ValueError(f"value_scale_cp 必须为正: {value_scale_cp}")
        if cache_entries <= 0:
            raise ValueError(f"cache_entries 必须为正: {cache_entries}")
        self.evaluator = evaluator
        self.value_scale_cp = float(value_scale_cp)
        self.cache_entries = int(cache_entries)
        self.feature_codec = feature_codec or FeatureCodec()
        self._cache: OrderedDict[tuple[int, int, int, int], int] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, game: GameState) -> int:
        """返回当前走子方视角分值；纯静态评估，重复/终局由搜索层处理。"""
        board = game.board
        last = game.moves[-1] if game.moves else None
        key = (
            board.zobrist_key,
            board.halfmove_clock,
            -1 if last is None else last.from_sq,
            -1 if last is None else last.to_sq,
        )
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return cached

        self.misses += 1
        value = float(self.evaluator.evaluate_value(self.feature_codec.encode(game)))
        if not math.isfinite(value):
            raise ValueError(f"网络 value 非有限值: {value!r}")
        score = int(round(value * self.value_scale_cp))
        self._cache[key] = score
        if len(self._cache) > self.cache_entries:
            self._cache.popitem(last=False)
        return score

    def clear_cache(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0
