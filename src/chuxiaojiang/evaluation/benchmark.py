"""标准对手包装与固定开局库。"""

from __future__ import annotations

import random
from dataclasses import replace

import numpy as np

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.network.evaluator import Evaluator
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine

OPENING_LINES: tuple[tuple[str, ...], ...] = (
    (),
    ("h2e2", "h9g7", "h0g2", "i9h9"),
    ("b2e2", "b9c7", "b0c2", "h9g7"),
    ("h0g2", "h9g7", "i0h0", "i9h9"),
    ("b0c2", "b9c7", "a0a1", "a9a8"),
    ("c0e2", "c9e7", "b0c2", "b9c7"),
)


def random_opening(plies: int, *, seed: int) -> tuple[str, ...]:
    """随机生成一条合法开局；到达终局时提前停止。

    自对弈与随机开局竞技场共用此函数，使用固定 seed 可复现。返回 ICCS
    着法序列，不包含任何策略标签。
    """
    if plies < 0:
        raise ValueError(f"开局手数不得为负: {plies}")
    game = GameState()
    rng = random.Random(seed)
    moves: list[str] = []
    for _ in range(plies):
        if game.game_status().result != GameResult.ONGOING:
            break
        legal = game.legal_moves()
        if not legal:
            break
        move = legal[rng.randrange(len(legal))]
        moves.append(move.iccs())
        game.make_move(move)
    return tuple(moves)


def build_random_openings(
    count: int,
    *,
    plies: int,
    seed: int,
) -> tuple[tuple[str, ...], ...]:
    """生成 ``count`` 条互不相同的随机开局；空间不足时用不同 seed 重试。

    相同 seed 与参数的结果稳定。随机开局只用于扩大对局局面覆盖，不写
    策略样本，不改变规则引擎的合法性判定。
    """
    if count < 0:
        raise ValueError(f"开局数量不得为负: {count}")
    if count == 0:
        return ()
    if plies <= 0:
        raise ValueError("随机开局至少需要 1 手")
    openings: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    attempts = max(count * 50, 1)
    for index in range(attempts):
        opening = random_opening(plies, seed=seed + index)
        if not opening or opening in seen:
            continue
        seen.add(opening)
        openings.append(opening)
        if len(openings) >= count:
            break
    if not openings:
        raise ValueError(f"无法生成随机开局: count={count} plies={plies}")
    return tuple(openings)


class RandomPlayer:
    """随机合法着法基线。"""

    def __init__(self, name: str = "random", seed: int = 42) -> None:
        self.name = name
        self._rng = random.Random(seed)

    def choose_move(self, game: GameState, time_ms: int) -> Move | None:
        legal = game.legal_moves()
        return self._rng.choice(legal) if legal else None


class PolicyPlayer:
    """监督学习纯策略网络：合法动作概率 argmax。"""

    def __init__(self, evaluator: Evaluator, name: str = "policy") -> None:
        self.name = name
        self.evaluator = evaluator
        self.feature_codec = FeatureCodec()
        self.action_codec = ActionCodec()

    def choose_move(self, game: GameState, time_ms: int) -> Move | None:
        legal = game.legal_moves()
        if not legal:
            return None
        actions = [self.action_codec.encode(move) for move in legal]
        policy, _value = self.evaluator.evaluate(
            self.feature_codec.encode(game), actions
        )
        return legal[int(np.argmax(policy))]


class SearchPlayer:
    """Alpha-Beta 搜索玩家；每步时限由竞技场传入。"""

    def __init__(
        self,
        engine: SearchEngine,
        search_config: SearchConfig,
        name: str = "search",
    ) -> None:
        self.name = name
        self.engine = engine
        self.search_config = search_config

    def choose_move(self, game: GameState, time_ms: int) -> Move | None:
        config = replace(self.search_config, time_limit_ms=time_ms)
        return self.engine.search(game, config).best_move
