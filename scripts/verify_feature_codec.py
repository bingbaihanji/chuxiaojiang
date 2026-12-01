"""FeatureCodec 自检：形状、走子方视角对称、将军与上一步通道。"""

from __future__ import annotations

import sys

import numpy as np

from chuxiaojiang.codec.feature_codec import FEATURE_VERSION, NUM_CHANNELS, FeatureCodec
from chuxiaojiang.core import piece
from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move

BOARD_H, BOARD_W = 10, 9
_FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    """记录单项校验结果，失败时保留标签与诊断信息用于最终汇总。"""
    if condition:
        print(f"PASS  {label}")
    else:
        _FAILURES.append(label)
        print(f"FAIL  {label}" + (f"：{detail}" if detail else ""))


def _nonzero_coords(plane: np.ndarray) -> list[tuple[int, int]]:
    """返回平面中非零格的 (rank, file) 坐标，用于失败诊断。"""
    return [(int(pos[0]), int(pos[1])) for pos in np.argwhere(plane != 0)]


def main() -> int:
    codec = FeatureCodec()
    check("FeatureCodec 版本为 1", FEATURE_VERSION == 1, str(FEATURE_VERSION))
    check("通道数为 19", NUM_CHANNELS == 19, str(NUM_CHANNELS))

    # 1. 初始局面（红先）：形状、dtype、各通道语义。
    game = GameState(START_FEN)
    features = codec.encode(game)
    check("初始局面形状 (19, 10, 9)", features.shape == (19, 10, 9), str(features.shape))
    check("初始局面 dtype float32", features.dtype == np.float32, str(features.dtype))
    own_sum = float(features[0:7].sum())
    enemy_sum = float(features[7:14].sum())
    check("通道 0–6 己方棋子合计 16", own_sum == 16.0, f"实际={own_sum}")
    check("通道 7–13 对方棋子合计 16", enemy_sum == 16.0, f"实际={enemy_sum}")
    check(
        "通道 14 全 1",
        bool(np.all(features[14] == 1.0)),
        f"异常格数={int(np.count_nonzero(features[14] != 1.0))}",
    )
    check(
        "通道 15 初始为 0",
        bool(np.all(features[15] == 0.0)),
        f"min={float(features[15].min())}, max={float(features[15].max())}",
    )
    check(
        "通道 16 初始全 0",
        bool(np.all(features[16] == 0.0)),
        f"非零计数={int(np.count_nonzero(features[16]))}",
    )
    check(
        "通道 17/18 初始全 0",
        bool(np.all(features[17] == 0.0) and np.all(features[18] == 0.0)),
        f"非零计数={int(np.count_nonzero(features[17]))}/"
        f"{int(np.count_nonzero(features[18]))}",
    )

    # 初始红方视角下己方帅/对方将的位置与各兵种通道计数。
    check(
        "初始己方帅位于 [0, 4]",
        float(features[0, 0, 4]) == 1.0 and float(features[0].sum()) == 1.0,
        f"通道 0 非零坐标={_nonzero_coords(features[0])}",
    )
    check(
        "初始对方将位于 [9, 4]",
        float(features[7, 9, 4]) == 1.0 and float(features[7].sum()) == 1.0,
        f"通道 7 非零坐标={_nonzero_coords(features[7])}",
    )
    expected_counts = [1, 2, 2, 2, 2, 2, 5]
    own_counts = [int(features[ch].sum()) for ch in range(7)]
    enemy_counts = [int(features[ch].sum()) for ch in range(7, 14)]
    check("己方各通道计数 [1,2,2,2,2,2,5]", own_counts == expected_counts, f"实际={own_counts}")
    check("对方各通道计数 [1,2,2,2,2,2,5]", enemy_counts == expected_counts, f"实际={enemy_counts}")

    # 2. 视角对称：初始局面恰为 180° 旋转 + 换色不变，w/b 编码必须逐元素相等。
    black_view = codec.encode(GameState(START_FEN.replace(" w ", " b ")))
    check(
        "w/b 视角逐元素相等",
        bool(np.array_equal(features, black_view)),
        f"差异计数={int(np.count_nonzero(features != black_view))}",
    )

    # 3. 将军通道：黑车沿 e 文件直线攻击红帅，红方走子应被将军。
    check_features = codec.encode(GameState("4k4/9/9/9/9/4r4/9/9/9/R3K4 w - - 0 1"))
    check(
        "被将军时通道 16 全 1",
        bool(np.all(check_features[16] == 1.0)),
        f"非零计数={int(np.count_nonzero(check_features[16]))}",
    )

    # 4. 上一步通道：初始局面走 a3a4 后为黑方视角，坐标需 180° 镜像。
    move_game = GameState(START_FEN)
    move_game.make_move(Move(27, 36))
    move_features = codec.encode(move_game)
    check(
        "a3a4 后走子方为黑",
        move_game.board.side_to_move == piece.BLACK,
        f"实际={move_game.board.side_to_move}",
    )
    check(
        "a3a4 后通道 15 = 1/120",
        bool(np.allclose(move_features[15], 1.0 / 120.0)),
        f"min={float(move_features[15].min())}, max={float(move_features[15].max())}",
    )
    expected_from = np.zeros((BOARD_H, BOARD_W), dtype=np.float32)
    expected_from[6, 8] = 1.0
    expected_to = np.zeros((BOARD_H, BOARD_W), dtype=np.float32)
    expected_to[5, 8] = 1.0
    check(
        "通道 17 仅 [6, 8] 为 1",
        bool(np.array_equal(move_features[17], expected_from)),
        f"实际非零坐标={_nonzero_coords(move_features[17])}",
    )
    check(
        "通道 18 仅 [5, 8] 为 1",
        bool(np.array_equal(move_features[18], expected_to)),
        f"实际非零坐标={_nonzero_coords(move_features[18])}",
    )

    if _FAILURES:
        print(f"FeatureCodec FAIL（{len(_FAILURES)} 项失败）")
        return 1
    print("FeatureCodec PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
