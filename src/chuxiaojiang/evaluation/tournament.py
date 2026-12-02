"""循环赛与 candidate→current 晋级判定。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from chuxiaojiang.evaluation.arena import MatchResult, Player, run_match
from chuxiaojiang.evaluation.elo import wilson_interval

MIN_PROMOTION_GAMES = 100


@dataclass(frozen=True)
class PromotionDecision:
    """晋级决策；不修改任何模型文件。"""

    promote: bool
    games: int
    score_rate: float
    lower_bound: float
    upper_bound: float
    reason: str


def round_robin(
    players: Sequence[Player],
    *,
    games_per_pair: int,
    openings: Sequence[Sequence[str]],
    max_plies: int = 120,
    time_ms: int = 100,
    seed: int = 42,
) -> list[MatchResult]:
    """对所有玩家对执行对局，返回每对结果。"""
    if len(players) < 2:
        raise ValueError("循环赛至少需要 2 个玩家")
    results: list[MatchResult] = []
    for first, second in combinations(players, 2):
        results.append(
            run_match(
                first,
                second,
                games=games_per_pair,
                openings=openings,
                max_plies=max_plies,
                time_ms=time_ms,
                seed=seed,
            )
        )
    return results


def decide_promotion(
    candidate: Player,
    current: Player,
    *,
    openings: Sequence[Sequence[str]],
    games: int = MIN_PROMOTION_GAMES,
    max_plies: int = 120,
    time_ms: int = 100,
    seed: int = 42,
) -> PromotionDecision:
    """候选对 current 的胜率单侧 95% 下界 >0.5 才晋级。"""
    if games < MIN_PROMOTION_GAMES:
        raise ValueError(
            f"晋级判定至少需要 {MIN_PROMOTION_GAMES} 局，实际 {games}"
        )
    result = run_match(
        candidate,
        current,
        games=games,
        openings=openings,
        max_plies=max_plies,
        time_ms=time_ms,
        seed=seed,
    )
    lower, upper = wilson_interval(result.score_rate, games)
    promote = lower > 0.5
    return PromotionDecision(
        promote=promote,
        games=games,
        score_rate=result.score_rate,
        lower_bound=lower,
        upper_bound=upper,
        reason=(
            f"{candidate.name} vs {current.name}: "
            f"{result.wins_a}W/{result.wins_b}L/{result.draws}D，"
            f"score={result.score_rate:.3f}，95% CI=[{lower:.3f}, {upper:.3f}]"
        ),
    )
