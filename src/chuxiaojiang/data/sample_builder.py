"""把一局已通过校验的 GameRecord 展开为带 180° 增强的训练样本。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import (
    BOARD_H,
    BOARD_W,
    NUM_CHANNELS,
    FeatureCodec,
    mirror_features,
)
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import BLACK, RED
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.data.game_record import GameRecord, tier_of

HALFMOVE_CLAMP = 120
_HALFMOVE_CHANNEL = 15
_CHECK_CHANNEL = 16

TRAIN_RESULTS = ("1-0", "0-1", "1/2-1/2", "*")


@dataclass(frozen=True)
class SampleBatch:
    """一局对局展开出的全部样本；数组均按 原始0, 镜像0, 原始1, 镜像1… 顺序排列。"""

    features: np.ndarray      # uint8 (N, 19, 10, 9)，通道 15/16 置 0
    action_ids: np.ndarray    # int32 (N,)
    values: np.ndarray        # float32 (N,)
    value_valid: np.ndarray   # uint8 (N,)
    halfmove: np.ndarray      # uint8 (N,) 0..120
    in_check: np.ndarray      # uint8 (N,)
    tiers: np.ndarray         # uint8 (N,) 0=A / 1=B
    game_ids: list[str]
    plies: np.ndarray         # int32 (N,)

    def __len__(self) -> int:
        return int(self.action_ids.shape[0])


def _value_for(result: str, side_to_move: int) -> tuple[float, int]:
    """按走子方视角把对局结果转换为 (value, value_valid)。"""
    if result == "*":
        return 0.0, 0
    if result == "1/2-1/2":
        return 0.0, 1
    if result == "1-0":
        return (1.0 if side_to_move == RED else -1.0), 1
    if result == "0-1":
        return (1.0 if side_to_move == BLACK else -1.0), 1
    raise ValueError(f"无法识别的对局结果: {result!r}")


def _empty_batch() -> SampleBatch:
    """构造零样本批次，保证空记录也有严格的 dtype/shape 契约。"""
    return SampleBatch(
        features=np.zeros((0, NUM_CHANNELS, BOARD_H, BOARD_W), dtype=np.uint8),
        action_ids=np.zeros((0,), dtype=np.int32),
        values=np.zeros((0,), dtype=np.float32),
        value_valid=np.zeros((0,), dtype=np.uint8),
        halfmove=np.zeros((0,), dtype=np.uint8),
        in_check=np.zeros((0,), dtype=np.uint8),
        tiers=np.zeros((0,), dtype=np.uint8),
        game_ids=[],
        plies=np.zeros((0,), dtype=np.int32),
    )


def build_samples(
    record: GameRecord, codec: ActionCodec, feature_codec: FeatureCodec
) -> SampleBatch:
    """逐手回放 GameRecord，生成 (features, action, value, tier) 样本及其镜像。

    调用契约：``record`` 必须是已通过 ``validator.validate_game`` 的记录；
    本函数不做合法性过滤，遇到回放异常直接抛出。

    Args:
        record: 已校验的对局记录（GameRecord 契约）。
        codec: 2086 维动作编解码器。
        feature_codec: 19 通道特征编码器。

    Returns:
        SampleBatch：原始样本后紧跟其镜像样本，顺序固定。
    """
    tier = tier_of(record.source)
    tier_id = 0 if tier == "A" else 1
    result = record.result
    if result not in TRAIN_RESULTS:
        raise ValueError(f"对局 {record.game_id} 的结果非法: {result!r}")

    if not record.moves:
        return _empty_batch()

    game = GameState(record.initial_fen)
    features_list: list[np.ndarray] = []
    action_ids: list[int] = []
    values: list[float] = []
    value_valid: list[int] = []
    halfmove: list[int] = []
    in_check: list[int] = []
    tiers: list[int] = []
    game_ids: list[str] = []
    plies: list[int] = []

    for ply, move_text in enumerate(record.moves):
        move = Move.from_iccs(move_text)
        # 样本描述走这一步之前的局面，视角为当前走子方。
        raw = feature_codec.encode(game)
        plane = (raw > 0.0).astype(np.uint8)
        plane[_HALFMOVE_CHANNEL, :, :] = 0
        plane[_CHECK_CHANNEL, :, :] = 0

        action_id = codec.encode(move)
        mirror_id = codec.mirror(action_id)
        value, valid = _value_for(result, game.board.side_to_move)
        half = min(game.board.halfmove_clock, HALFMOVE_CLAMP)
        check = 1 if is_in_check(game.board) else 0

        features_list.append(plane)
        action_ids.append(action_id)
        values.append(value)
        value_valid.append(valid)
        halfmove.append(half)
        in_check.append(check)
        tiers.append(tier_id)
        game_ids.append(record.game_id)
        plies.append(ply)

        # 镜像样本：特征与动作做 180° 旋转 + 换色；当前走子方变为原对手，
        # 因此 value 取反（和棋/未知的 0 不变），其余标签字段不变。
        features_list.append(mirror_features(plane))
        action_ids.append(mirror_id)
        values.append(-value)
        value_valid.append(valid)
        halfmove.append(half)
        in_check.append(check)
        tiers.append(tier_id)
        game_ids.append(record.game_id)
        plies.append(ply)

        game.make_move(move)

    features = np.stack(features_list).astype(np.uint8, copy=False)
    return SampleBatch(
        features=features,
        action_ids=np.asarray(action_ids, dtype=np.int32),
        values=np.asarray(values, dtype=np.float32),
        value_valid=np.asarray(value_valid, dtype=np.uint8),
        halfmove=np.asarray(halfmove, dtype=np.uint8),
        in_check=np.asarray(in_check, dtype=np.uint8),
        tiers=np.asarray(tiers, dtype=np.uint8),
        game_ids=game_ids,
        plies=np.asarray(plies, dtype=np.int32),
    )
