"""Elo 公式、score rate 与置信区间。"""

from __future__ import annotations

import math


def expected_score(rating_a: float, rating_b: float) -> float:
    """标准 Elo 期望分：E_A = 1 / (1 + 10^((R_B - R_A)/400))。"""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def score_rate(wins: int, losses: int, draws: int) -> float:
    """对局得分率：胜 1、和 0.5、负 0。"""
    games = wins + losses + draws
    if games <= 0:
        raise ValueError(f"对局数必须为正: {games}")
    return (wins + 0.5 * draws) / games


def elo_difference(score: float) -> float:
    """由得分率反推 Elo 差；0/1 用极小值钳制，避免无穷。"""
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score 必须在 [0,1]: {score}")
    clamped = min(max(score, 1e-6), 1.0 - 1e-6)
    return 400.0 * math.log10(clamped / (1.0 - clamped))


def wilson_interval(score: float, trials: int, z: float = 1.96) -> tuple[float, float]:
    """得分率 Wilson 置信区间（允许和棋的半步得分，截断到 [0,1]）。"""
    if trials <= 0:
        raise ValueError(f"trials 必须为正: {trials}")
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score 必须在 [0,1]: {score}")
    n = float(trials)
    denominator = 1.0 + z * z / n
    center = (score + z * z / (2.0 * n)) / denominator
    margin = (z / denominator) * math.sqrt(
        max(score * (1.0 - score) / n + z * z / (4.0 * n * n), 0.0)
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def update_rating(
    rating: float, opponent_rating: float, score: float, k: float = 32.0
) -> float:
    """单局/赛事 Elo 更新：R' = R + K·(S - E)。"""
    if k <= 0.0:
        raise ValueError(f"k 必须为正: {k}")
    return rating + k * (score - expected_score(rating, opponent_rating))
