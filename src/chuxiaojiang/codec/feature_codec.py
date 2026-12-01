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
