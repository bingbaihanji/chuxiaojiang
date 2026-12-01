"""三次重复局面与长将判定的纯函数实现。

规则口径（与 Readme §4.1 一致，MVP）：
- 当前局面键在历史中出现不足三次：未构成三次重复，对局继续。
- 达到三次重复后，取当前键的首次出现下标 first 与当前末态下标 last，
  检查区间手 ``[first, last)`` 内两方的将军情况：
  - 恰有一方在区间内的每一手都是将军：该方判负（长将）；
  - 其余情况（双方均非全程将军，或双方均为全程将军）：判和。
  "一将一闲"等竞赛细则留待后续细化，不在 MVP 中实现。
"""

from collections.abc import Sequence
from dataclasses import dataclass

from chuxiaojiang.core.piece import BLACK, RED

VERDICT_NONE = "none"
VERDICT_DRAW = "draw"
VERDICT_PERPETUAL_CHECK_LOSS = "perpetual_check_loss"


@dataclass(frozen=True)
class RepetitionVerdict:
    """重复局面判定结果。

    kind 取值为 ``VERDICT_NONE`` / ``VERDICT_DRAW`` / ``VERDICT_PERPETUAL_CHECK_LOSS``；
    losing_side 仅在长将判负时为 +1（红）或 -1（黑），其余为 0。
    """

    kind: str
    losing_side: int = 0


def classify_repetition(
    keys: Sequence[int],
    check_flags: Sequence[bool],
    mover_sides: Sequence[int],
    current_key: int,
) -> RepetitionVerdict:
    """判定当前局面是否构成三次重复，并在重复区间内区分长将与判和。

    Args:
        keys: 历史局面键，``keys[0]`` 为初始局面，``keys[i]`` 为第 i 手后局面键。
        check_flags: ``check_flags[i]`` 表示第 i 手是否将军。
        mover_sides: ``mover_sides[i]`` 表示第 i 手的走子方（+1 红 / -1 黑）。
        current_key: 当前局面的 Zobrist 键。

    Returns:
        RepetitionVerdict。
    """
    if not keys:
        raise ValueError("keys 不能为空：keys[0] 应为初始局面键")
    if len(check_flags) != len(keys) - 1 or len(mover_sides) != len(keys) - 1:
        raise ValueError(
            "历史长度不一致："
            f"keys={len(keys)}, check_flags={len(check_flags)}, mover_sides={len(mover_sides)}"
        )
    if keys[-1] != current_key:
        raise ValueError(
            f"当前局面键与历史末态不一致：keys[-1]={keys[-1]!r}, current_key={current_key!r}"
        )

    occurrences = [index for index, key in enumerate(keys) if key == current_key]
    if len(occurrences) < 3:
        return RepetitionVerdict(VERDICT_NONE)

    first = occurrences[0]
    last = len(keys) - 1

    red_all_check = _side_checks_every_ply(check_flags, mover_sides, first, last, RED)
    black_all_check = _side_checks_every_ply(check_flags, mover_sides, first, last, BLACK)
    # check_flags[i] 表示第 i 手的走子方将军，故全程将军的一方即长将方，判其负。
    if red_all_check and not black_all_check:
        return RepetitionVerdict(VERDICT_PERPETUAL_CHECK_LOSS, RED)
    if black_all_check and not red_all_check:
        return RepetitionVerdict(VERDICT_PERPETUAL_CHECK_LOSS, BLACK)
    return RepetitionVerdict(VERDICT_DRAW)


def _side_checks_every_ply(
    check_flags: Sequence[bool],
    mover_sides: Sequence[int],
    first: int,
    last: int,
    side: int,
) -> bool:
    """判断区间手 ``[first, last)`` 内 side 是否至少有一手且每一手都将军。"""
    flags = [
        check_flags[index] for index in range(first, last) if mover_sides[index] == side
    ]
    return bool(flags) and all(flags)
