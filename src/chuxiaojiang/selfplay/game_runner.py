"""单局自对弈：搜索选着、记录每个搜索局面的软/硬策略目标与终局价值。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec, mirror_features
from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import BLACK, RED
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.data.game_record import make_game_id
from chuxiaojiang.notation.chinese_notation import format_chinese_move, format_round_move
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine, SearchResult
from chuxiaojiang.selfplay.config import SelfPlayConfig
from chuxiaojiang.selfplay.replay_buffer import SelfPlaySample

_HALFMOVE_CLAMP = 120
_HALFMOVE_CHANNEL = 15
_CHECK_CHANNEL = 16


@dataclass(frozen=True)
class SelfPlayGame:
    """一局自对弈的完整结果与逐手样本。"""

    game_id: str
    opening: tuple[str, ...]
    moves: tuple[str, ...]
    result: str
    reason: str
    samples: tuple[SelfPlaySample, ...]
    plies: int

    @property
    def content_key(self) -> str:
        """着法+结果哈希；重复对局共享该键，用于划分时避免泄漏。"""
        return self.game_id.rsplit("-", 1)[-1]

    def __post_init__(self) -> None:
        if self.plies != len(self.moves):
            raise ValueError(
                f"plies={self.plies} 与 moves 长度 {len(self.moves)} 不一致"
            )
        if self.result not in ("1-0", "0-1", "1/2-1/2"):
            raise ValueError(f"result 非法: {self.result!r}")


def _result_text(status_result: GameResult) -> str:
    if status_result == GameResult.RED_WIN:
        return "1-0"
    if status_result == GameResult.BLACK_WIN:
        return "0-1"
    return "1/2-1/2"


def _value_for_result(result: str, side: int) -> float:
    if result == "1/2-1/2":
        return 0.0
    winner = RED if result == "1-0" else BLACK
    return 1.0 if side == winner else -1.0


def _mirror_policy_target(
    target: NDArray[np.float32], codec: ActionCodec
) -> NDArray[np.float32]:
    """把 2086 维软目标映射到 180° 旋转 + 换色后的动作空间。"""
    mirrored = np.zeros_like(target)
    for action in np.flatnonzero(target):
        mirrored[codec.mirror(int(action))] += target[action]
    total = float(mirrored.sum())
    if total > 0.0:
        mirrored /= total
    return mirrored


def _mirror_sample(sample: SelfPlaySample, codec: ActionCodec) -> SelfPlaySample:
    """生成同一局面的换色镜像样本；value 由最终结果按新走子方视角重算。"""
    return replace(
        sample,
        features=mirror_features(sample.features),
        action_id=codec.mirror(sample.action_id),
        policy_target=(
            _mirror_policy_target(sample.policy_target, codec)
            if sample.policy_target is not None
            else None
        ),
        value_target=-sample.value_target,
        side_to_move=-sample.side_to_move,
    )


class SelfPlayGameRunner:
    """用同一搜索配置对弈并生成训练样本。

    只记录搜索决策的局面；固定开局的着法不产生策略目标。目标模式为
    ``best_move`` 时不写 policy_target，为 ``search_score_soft`` 时依据根节点
    分值生成 2086 维分布。
    """

    def __init__(
        self,
        engine: SearchEngine,
        config: SelfPlayConfig,
        *,
        model_version: str = "unknown",
        model_sha256: str = "",
        run_id: str = "selfplay",
        seed: int = 42,
        action_codec: ActionCodec | None = None,
        feature_codec: FeatureCodec | None = None,
    ) -> None:
        self.engine = engine
        self.config = config
        self.model_version = str(model_version)
        self.model_sha256 = str(model_sha256)
        self.run_id = str(run_id)
        self.action_codec = action_codec or ActionCodec()
        self.feature_codec = feature_codec or FeatureCodec()
        self._rng = np.random.default_rng(int(seed))
        self.search_config = SearchConfig(
            max_depth=config.max_depth,
            time_limit_ms=config.time_limit_ms,
            max_nodes=None,
            transposition_table_mb=config.transposition_table_mb,
            quiescence=config.quiescence,
            quiescence_max_depth=config.quiescence_max_depth,
            policy_ordering=config.policy_ordering,
            evaluation_backend=config.evaluation_backend,
            # 自对弈需要完整的根节点分值用于软目标与开局探索采样。
            full_root_scores=True,
        )
        self.search_config_metadata = asdict(self.search_config)
        self.search_config_version = "sha256:" + hashlib.sha256(
            json.dumps(
                self.search_config_metadata, ensure_ascii=True, sort_keys=True
            ).encode("utf-8")
        ).hexdigest()
        self._pending_red: tuple[int, str] | None = None

    def play(
        self,
        opening: tuple[str, ...] = (),
        *,
        game_index: int = 0,
    ) -> SelfPlayGame:
        """执行一局；固定开局必须合法。"""
        self.engine.clear()
        game = GameState()
        self._pending_red = None
        for text in opening:
            move = Move.from_iccs(text)
            if move not in game.legal_moves():
                raise ValueError(f"固定开局着法非法: {text}")
            self._record_move(game, move)
            game.make_move(move)

        pending: list[SelfPlaySample] = []
        while len(game.moves) < self.config.max_plies:
            status = game.game_status()
            if status.result != GameResult.ONGOING:
                break
            result = self.engine.search(game, self.search_config)
            if result.best_move is None:
                break
            if result.best_move not in game.legal_moves():
                raise ValueError(f"搜索返回非法着法: {result.best_move.iccs()}")
            selected_move = self._choose_move(game, result)

            features, halfmove, in_check = self._encode(game)
            target = self._policy_target(game, result)
            sample = SelfPlaySample(
                features=features,
                action_id=self.action_codec.encode(result.best_move),
                policy_target=target,
                value_target=0.0,
                value_valid=1,
                halfmove=halfmove,
                in_check=in_check,
                tier=0,
                game_id="pending",
                ply=len(game.moves),
                side_to_move=game.board.side_to_move,
                model_version=self.model_version,
                search_config_version=self.search_config_version,
            )
            pending.append(sample)
            if self.config.mirror_augmentation:
                pending.append(_mirror_sample(sample, self.action_codec))
            self._record_move(game, selected_move)
            game.make_move(selected_move)

        self._flush_move_log()
        status = game.game_status()
        if status.result == GameResult.ONGOING:
            result_text = "1/2-1/2"
            reason = "max_plies"
        else:
            result_text = _result_text(status.result)
            reason = status.reason or "terminal"

        moves = tuple(game.iccs_moves())
        game_id = (
            f"selfplay-{self.run_id}-{game_index:04d}-"
            f"{make_game_id(START_FEN, list(moves), result_text)}"
        )
        truncated = reason == "max_plies"
        samples = tuple(
            replace(
                sample,
                game_id=game_id,
                value_target=_value_for_result(
                    result_text, sample.side_to_move
                ),
                # 截断对局没有真实胜负，value 标签不可信；保留 0 但标记无效。
                value_valid=0 if truncated else sample.value_valid,
            )
            for sample in pending
        )
        return SelfPlayGame(
            game_id=game_id,
            opening=tuple(opening),
            moves=moves,
            result=result_text,
            reason=reason,
            samples=samples,
            plies=len(moves),
        )

    def _choose_move(self, game: GameState, result: SearchResult) -> Move:
        """前 ``temperature_threshold`` 手按根节点分值采样，之后取最佳着法。

        采样只改变自对弈的实际走子，不改变训练目标：硬目标仍记录
        ``best_move``，软目标仍由根节点全部分值生成。这样既增加对局
        多样性，又保持搜索增强标签的质量。
        """
        best = result.best_move
        if best is None:
            raise ValueError("搜索无最佳着法")
        threshold = self.config.temperature_threshold
        if threshold <= 0 or len(game.moves) >= threshold or not result.move_scores:
            return best

        legal = game.legal_moves()
        if len(legal) <= 1:
            return best
        scores = {move: score for move, score in result.move_scores}
        fallback = min((score for _, score in result.move_scores), default=result.score)
        values = np.asarray(
            [scores.get(move, fallback) for move in legal], dtype=np.float64
        )
        values -= values.max()
        weights = np.exp(values / self.config.target_temperature_cp)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            return best
        index = int(self._rng.choice(len(legal), p=weights / total))
        return legal[index]

    def _record_move(self, game: GameState, move: Move) -> None:
        """按回合缓存红方记谱，黑方落子后成对输出中文记谱。"""
        if not self.config.log_moves:
            return
        side = game.board.side_to_move
        round_number = len(game.moves) // 2 + 1
        notation = format_chinese_move(game.board, side, move)
        if side == RED:
            self._pending_red = (round_number, notation)
            return
        if self._pending_red is None:
            logger.info("第{}回合: 黑: {}", round_number, notation)
            return
        pending_round, red_notation = self._pending_red
        if pending_round != round_number:
            logger.info("{}", format_round_move(pending_round, RED, red_notation))
            logger.info("第{}回合: 黑: {}", round_number, notation)
        else:
            logger.info(
                "{}; 黑: {}",
                format_round_move(round_number, RED, red_notation),
                notation,
            )
        self._pending_red = None

    def _flush_move_log(self) -> None:
        """输出只有红方着法的最后半回合（例如红方将死）。"""
        if self._pending_red is None:
            return
        round_number, notation = self._pending_red
        logger.info("{}", format_round_move(round_number, RED, notation))
        self._pending_red = None

    def _encode(
        self, game: GameState
    ) -> tuple[NDArray[np.uint8], int, int]:
        raw = self.feature_codec.encode(game)
        plane = (raw > 0.0).astype(np.uint8)
        plane[_HALFMOVE_CHANNEL, :, :] = 0
        plane[_CHECK_CHANNEL, :, :] = 0
        halfmove = min(game.board.halfmove_clock, _HALFMOVE_CLAMP)
        return plane, halfmove, 1 if is_in_check(game.board) else 0

    def _policy_target(
        self, game: GameState, result: SearchResult
    ) -> NDArray[np.float32] | None:
        if self.config.target_mode == "best_move":
            return None
        if result.best_move is None:
            raise ValueError("搜索无最佳着法，无法生成软目标")

        legal = game.legal_moves()
        scores = {move: score for move, score in result.move_scores}
        best_action = self.action_codec.encode(result.best_move)
        target = np.zeros(self.action_codec.size, dtype=np.float32)

        values = np.asarray(
            [scores.get(move, result.score) for move in legal], dtype=np.float64
        )
        values -= values.max()
        weights = np.exp(values / self.config.target_temperature_cp)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            target[best_action] = 1.0
            return target

        weights /= total
        for move, probability in zip(legal, weights, strict=True):
            target[self.action_codec.encode(move)] = np.float32(probability)
        if float(target.sum()) <= 0.0:
            target[best_action] = 1.0
        else:
            target /= float(target.sum())
        return target
