"""迭代加深搜索入口：持久置换表、PVS、窄窗口与叶子评估选择。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.network.evaluator import Evaluator
from chuxiaojiang.search.alphabeta import RootResult, search_root
from chuxiaojiang.search.constants import INF, MATE_SCORE, MATE_THRESHOLD
from chuxiaojiang.search.evaluation import evaluate_game
from chuxiaojiang.search.leaf_evaluator import NetworkLeafEvaluator
from chuxiaojiang.search.move_ordering import MoveOrderer
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.time_manager import SearchAbort, TimeManager
from chuxiaojiang.search.transposition_table import TranspositionTable


@dataclass(frozen=True)
class SearchProgress:
    """一层完整搜索结束时的进度快照，供协议层输出 info。"""

    depth: int
    score: int
    nodes: int
    elapsed_ms: float
    pv: tuple[Move, ...] = ()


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
    pv: tuple[Move, ...] = ()


class SearchEngine:
    """迭代加深 Alpha-Beta；置换表在多次搜索间复用。

    ``evaluation_backend="handcrafted"`` 时叶子评估保持原有手工分；
    ``"network"`` 时使用 Evaluator 的 value 头，并通过静态评估缓存降低
    重复局面的前向开销。
    """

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
        self._table: TranspositionTable | None = None
        self._table_mb: int | None = None
        self._network_leaf: NetworkLeafEvaluator | None = None
        self._network_leaf_scale: float | None = None

    def clear(self) -> None:
        """清空跨搜索的置换表与网络叶子缓存；新对局开始时调用。"""
        if self._table is not None:
            self._table.clear()
        if self._network_leaf is not None:
            self._network_leaf.clear_cache()

    def search(
        self,
        game: GameState,
        config: SearchConfig | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
        banned_moves: Sequence[Move] = (),
        on_iteration: Callable[[SearchProgress], None] | None = None,
    ) -> SearchResult:
        """搜索当前局面；超时或收到停止请求时返回上一完整深度的最佳着法。

        ``banned_moves`` 只作用于根节点合法着法（UCCI banmoves）；全部着法
        被禁时返回无最佳着法，由协议层输出 ``bestmove 0000``。
        """
        limits = config or self.default_config
        banned = frozenset(banned_moves)
        legal = [move for move in game.legal_moves() if move not in banned]
        if not legal:
            return SearchResult(None, -MATE_SCORE, 0, 0, 0.0, 0, True)

        policy_scores = self._policy_scores(game, legal) if (
            limits.policy_ordering and self.evaluator is not None
        ) else None

        table = self._table_for(limits)
        leaf_evaluator = self._leaf_for(limits)
        hits_before = table.hits
        time_manager = TimeManager(
            time_limit_ms=limits.time_limit_ms,
            max_nodes=limits.max_nodes,
            soft_time_limit_ms=limits.soft_time_limit_ms,
            should_stop=should_stop,
        )
        orderer = MoveOrderer()
        fallback = RootResult(leaf_evaluator(game), legal[0])
        completed_depth = 0
        previous_score: int | None = None
        last_pv: tuple[Move, ...] = ()

        for depth in range(1, limits.max_depth + 1):
            alpha, beta = self._root_window(limits, depth, previous_score)
            result: RootResult | None = None
            attempts = 0
            while True:
                try:
                    result = search_root(
                        game,
                        depth,
                        evaluate=leaf_evaluator,
                        orderer=orderer,
                        tt=table,
                        time_manager=time_manager,
                        config=limits,
                        policy_scores=policy_scores,
                        alpha=alpha,
                        beta=beta,
                        pvs=not limits.full_root_scores,
                        root_moves=legal,
                    )
                except SearchAbort:
                    result = None
                    break
                if alpha < result.score < beta or (
                    alpha == -INF and beta == INF
                ):
                    break
                # 窄窗口失败：围绕上一完整深度分值扩大窗口后重搜本层。
                attempts += 1
                if attempts >= 3 or limits.aspiration_window_cp <= 0:
                    alpha, beta = -INF, INF
                else:
                    window = limits.aspiration_window_cp * (2**attempts)
                    base = previous_score if previous_score is not None else result.score
                    alpha = max(-INF, base - window)
                    beta = min(INF, base + window)
            if result is None:
                break
            if result.best_move is not None:
                fallback = result
                completed_depth = depth
            previous_score = result.score
            last_pv = principal_variation(game, table, depth)
            if on_iteration is not None:
                on_iteration(
                    SearchProgress(
                        depth=depth,
                        score=result.score,
                        nodes=time_manager.nodes,
                        elapsed_ms=time_manager.elapsed_ms(),
                        pv=last_pv,
                    )
                )
            if abs(result.score) >= MATE_THRESHOLD:
                break
            if time_manager.soft_stopped:
                break

        return SearchResult(
            best_move=fallback.best_move,
            score=fallback.score,
            depth=completed_depth,
            nodes=time_manager.nodes,
            elapsed_ms=time_manager.elapsed_ms(),
            tt_hits=table.hits - hits_before,
            fallback=completed_depth == 0,
            move_scores=fallback.move_scores,
            pv=last_pv,
        )

    def _root_window(
        self,
        config: SearchConfig,
        depth: int,
        previous_score: int | None,
    ) -> tuple[int, int]:
        if (
            config.full_root_scores
            or previous_score is None
            or depth < config.aspiration_min_depth
            or config.aspiration_window_cp <= 0
        ):
            return -INF, INF
        window = config.aspiration_window_cp
        return max(-INF, previous_score - window), min(INF, previous_score + window)

    def _table_for(self, config: SearchConfig) -> TranspositionTable:
        size_mb = config.transposition_table_mb
        if self._table is None or self._table_mb != size_mb:
            self._table = TranspositionTable(size_mb)
            self._table_mb = size_mb
        return self._table

    def _leaf_for(self, config: SearchConfig) -> Callable[[GameState], int]:
        if config.evaluation_backend == "handcrafted":
            return evaluate_game
        if self.evaluator is None:
            raise ValueError("evaluation_backend=network 需要 Evaluator")
        if (
            self._network_leaf is None
            or self._network_leaf_scale != config.value_scale_cp
        ):
            self._network_leaf = NetworkLeafEvaluator(
                self.evaluator,
                value_scale_cp=config.value_scale_cp,
            )
            self._network_leaf_scale = config.value_scale_cp
        return self._network_leaf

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


def principal_variation(
    game: GameState,
    table: TranspositionTable,
    max_plies: int,
) -> tuple[Move, ...]:
    """从 TT 最佳着法链提取 PV；只读 probe，不改变调用方局面。"""
    moves: list[Move] = []
    made = 0
    try:
        while len(moves) < max_plies:
            entry = table.peek(game.board.zobrist_key)
            if entry is None or entry.best_move is None:
                break
            move = entry.best_move
            if move not in game.legal_moves():
                break
            moves.append(move)
            game.make_move(move)
            made += 1
    finally:
        for _ in range(made):
            game.unmake_move()
    return tuple(moves)
