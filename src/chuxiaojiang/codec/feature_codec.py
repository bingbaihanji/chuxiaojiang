"""19 通道棋盘特征编码器，统一输出当前走子方视角。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.piece import BLACK, piece_color, piece_type
from chuxiaojiang.core.rule_validator import is_in_check
from chuxiaojiang.notation.iccs import (
    BOARD_FILES,
    BOARD_RANKS,
    BOARD_SIZE,
    mirror_index,
    square_file,
    square_rank,
)

FEATURE_VERSION = 1
NUM_CHANNELS = 19
BOARD_H = BOARD_RANKS
BOARD_W = BOARD_FILES

# 通道布局：0–6 己方棋子，7–13 对方棋子，14 走子方常量，15 半回合计数，
# 16 被将军，17/18 上一步起点/终点。
_PIECE_TYPES = 7
_CONSTANT_CHANNEL = 14
_HALFMOVE_CHANNEL = 15
_CHECK_CHANNEL = 16
_LAST_FROM_CHANNEL = 17
_LAST_TO_CHANNEL = 18

# 半回合计数归一化上限；与基线口径一致，超过 120 的步数一律按 120 处理。
_HALFMOVE_CLAMP = 120


def _view_square(side: int, square: int) -> int:
    """按当前走子方视角转换坐标：黑方走子时做 180° 镜像。"""
    return square if side != BLACK else mirror_index(square)


class FeatureCodec:
    """把 GameState 编码为 (19, 10, 9) float32 特征，行=rank、列=file。"""

    def encode(self, game: GameState) -> NDArray[np.float32]:
        """返回当前走子方视角的特征张量；走子方为黑方时全部坐标做 180° 镜像。"""
        board = game.board
        side = board.side_to_move
        features = np.zeros((NUM_CHANNELS, BOARD_H, BOARD_W), dtype=np.float32)

        for square in range(BOARD_SIZE):
            piece = board.squares[square]
            if piece == 0:
                continue
            # 按己方/对方而非红黑入通道，消除红黑对称带来的学习负担。
            channel = piece_type(piece) - 1
            if piece_color(piece) != side:
                channel += _PIECE_TYPES
            view_square = _view_square(side, square)
            features[channel, square_rank(view_square), square_file(view_square)] = 1.0

        # 通道 14 在走子方视角下恒为 1，是既定基线中的冗余常量，保留以保持
        # 19 通道口径与 checkpoint 的 feature_version 稳定。
        features[_CONSTANT_CHANNEL, :, :] = 1.0
        features[_HALFMOVE_CHANNEL, :, :] = (
            min(board.halfmove_clock, _HALFMOVE_CLAMP) / _HALFMOVE_CLAMP
        )
        if is_in_check(board):
            features[_CHECK_CHANNEL, :, :] = 1.0

        if game.moves:
            last_move = game.moves[-1]
            for channel, square in (
                (_LAST_FROM_CHANNEL, last_move.from_sq),
                (_LAST_TO_CHANNEL, last_move.to_sq),
            ):
                view_square = _view_square(side, square)
                features[channel, square_rank(view_square), square_file(view_square)] = 1.0

        return features


# 镜像后的通道排列：0–6（己方）与 7–13（对方）互换，14/15/16 保持，17/18 随棋盘旋转。
_MIRROR_CHANNEL_ORDER = np.array(
    [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 18], dtype=np.intp
)


def mirror_features(features: NDArray[np.generic]) -> NDArray[np.generic]:
    """对 (19,10,9) 或 (N,19,10,9) 特征做 180° 旋转 + 红黑互换。

    通道轴为 -3；棋盘坐标先经 ``rot90`` 旋转 180°，再交换通道 0–6 与 7–13，
    通道 14/15/16 保持，通道 17/18（上一步起点/终点）随棋盘旋转。
    输入输出 dtype 一致，不修改入参，返回新数组。

    Raises:
        ValueError: 输入维度或形状不符合 19×10×9 特征布局。
    """
    array = np.asarray(features)
    expected_tail = (NUM_CHANNELS, BOARD_H, BOARD_W)
    if array.ndim == 3:
        if array.shape != expected_tail:
            raise ValueError(f"特征形状应为 {expected_tail}，实际为 {array.shape}")
    elif array.ndim == 4:
        if array.shape[1:] != expected_tail:
            expected = f"(N,{NUM_CHANNELS},{BOARD_H},{BOARD_W})"
            raise ValueError(f"特征形状应为 {expected}，实际为 {array.shape}")
    else:
        raise ValueError(f"特征维度应为 3 或 4，实际为 {array.ndim}：shape={array.shape}")

    rotated = np.rot90(array, 2, axes=(-2, -1))
    return np.take(rotated, _MIRROR_CHANNEL_ORDER, axis=-3)


# 公开别名：训练读取分片时由 halfmove / in_check 重建这两个通道。
HALFMOVE_CHANNEL = _HALFMOVE_CHANNEL
CHECK_CHANNEL = _CHECK_CHANNEL
HALFMOVE_CLAMP = _HALFMOVE_CLAMP


def restore_feature_channels(
    features: NDArray[np.generic],
    halfmove: NDArray[np.generic] | np.integer,
    in_check: NDArray[np.generic] | np.integer,
) -> NDArray[np.float32]:
    """把分片中置 0 的通道 15/16 由 halfmove/in_check 重建为 float32 特征。

    支持 (19,10,9) 单样本与 (N,19,10,9) 批数据；通道 15 赋
    ``min(halfmove,120)/120``（分片已截断到 0..120），通道 16 赋 0/1。
    不修改入参。

    Raises:
        ValueError: 形状不符合 19×10×9 特征布局，或 halfmove/in_check 形状不匹配。
    """
    array = np.asarray(features)
    expected = (NUM_CHANNELS, BOARD_H, BOARD_W)
    if array.ndim == 3:
        if array.shape != expected:
            raise ValueError(f"特征形状应为 {expected}，实际为 {array.shape}")
        half = np.minimum(np.asarray(halfmove, dtype=np.float32), HALFMOVE_CLAMP)
        check = np.asarray(in_check, dtype=np.float32)
        if half.ndim != 0 or check.ndim != 0:
            raise ValueError("单样本特征的 halfmove/in_check 必须为标量")
    elif array.ndim == 4:
        if array.shape[1:] != expected:
            raise ValueError(
                f"特征形状应为 (N,{NUM_CHANNELS},{BOARD_H},{BOARD_W})，实际为 {array.shape}"
            )
        half = np.minimum(
            np.asarray(halfmove, dtype=np.float32).reshape(-1), HALFMOVE_CLAMP
        )
        check = np.asarray(in_check, dtype=np.float32).reshape(-1)
        if half.shape != (array.shape[0],) or check.shape != (array.shape[0],):
            raise ValueError("批特征的 halfmove/in_check 长度必须与批大小一致")
        half = half.reshape(-1, 1, 1)
        check = check.reshape(-1, 1, 1)
    else:
        raise ValueError(f"特征维度应为 3 或 4，实际为 {array.ndim}")

    out = array.astype(np.float32, copy=True)
    out[..., HALFMOVE_CHANNEL, :, :] = half / HALFMOVE_CLAMP
    out[..., CHECK_CHANNEL, :, :] = check
    return out
