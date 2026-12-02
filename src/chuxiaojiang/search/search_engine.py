"""迭代加深搜索入口：超时回退、Policy 排序与 TT 复用。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.network.evaluator import Evaluator
from chuxiaojiang.search.alphabeta import RootResult, search_root
from chuxiaojiang.search.constants import MATE_SCORE, MATE_THRESHOLD
from chuxiaojiang.search.evaluation import evaluate as evaluate_hand
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.time_manager import SearchAbort, TimeManager
from chuxiaojiang.search.transposition_table import TranspositionTable


@dataclass(frozen=True)
class SearchResult:
    """一次搜索的结果；fallback=True 表示首层未完成、返回保守合法着法。"""

    best_move: Move | None
    score: int
    depth: int
    nodes: int
    elapsed_ms: float
    tt_hits: int
    fallback: bool
    move_scores: tuple[tuple[Move, int], ...] = ()


class SearchEngine:
    """迭代加深 Alpha-Beta；NN 评估器仅用于根节点 Policy 排序。"""

    def __init__(
        self,
        evaluator: Evaluator | None = None,
        *,
        default_config: SearchConfig | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.default_config = default_config or SearchConfig()
        self._feature_codec: FeatureCodec | None = None
        self._action_codec: ActionCodec | None = None

    def search(
        self,
        game: GameState,
        config: SearchConfig | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> SearchResult:
        """搜索当前局面；超时或收到停止请求时返回上一完整深度的最佳着法。"""
        limits = config or self.default_config
        legal = game.legal_moves()
        if not legal:
            return SearchResult(None, -MATE_SCORE, 0, 0, 0.0, 0, True)

        policy_scores = self._policy_scores(game, legal) if (
            limits.policy_ordering and self.evaluator is not None
        ) else None

        time_manager = TimeManager(
            limits.time_limit_ms,
            limits.max_nodes,
            should_stop=should_stop,
        )
        table = TranspositionTable(limits.transposition_table_mb)
        orderer = MoveOrderer()
        fallback = RootResult(evaluate_hand(game.board), legal[0])
        completed_depth = 0

        for depth in range(1, limits.max_depth + 1):
            try:
                result = search_root(
                    game,
                    depth,
                    evaluate=evaluate_hand,
                    orderer=orderer,
                    tt=table,
                    time_manager=time_manager,
                    config=limits,
                    policy_scores=policy_scores,
                )
            except SearchAbort:
                break
            if result.best_move is not None:
                fallback = result
                completed_depth = depth
            if abs(result.score) >= MATE_THRESHOLD:
                break
            if time_manager.stopped:
                break

        return SearchResult(
            best_move=fallback.best_move,
            score=fallback.score,
            depth=completed_depth,
            nodes=time_manager.nodes,
            elapsed_ms=time_manager.elapsed_ms(),
            tt_hits=table.hits,
            fallback=completed_depth == 0,
            move_scores=fallback.move_scores,
        )

    def _policy_scores(self, game: GameState, moves: list[Move]) -> dict[Move, float]:
        """根节点 NN Policy 概率，映射到内部 Move。"""
        if self._feature_codec is None:
            self._feature_codec = FeatureCodec()
        if self._action_codec is None:
            self._action_codec = ActionCodec()
        assert self.evaluator is not None
        features = self._feature_codec.encode(game)
        actions = [self._action_codec.encode(move) for move in moves]
        policy, _value = self.evaluator.evaluate(features, actions)
        if len(policy) != len(moves):
            raise ValueError(
                f"evaluator policy 长度 {len(policy)} 与合法着法数 {len(moves)} 不一致"
            )
        return {move: float(probability) for move, probability in zip(moves, policy, strict=True)}
