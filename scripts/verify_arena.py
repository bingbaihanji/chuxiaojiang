"""阶段 6 竞技场自检：Elo、开局合法性、红黑互换与晋级判定。"""

from __future__ import annotations

from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.evaluation.arena import run_match
from chuxiaojiang.evaluation.benchmark import OPENING_LINES, RandomPlayer
from chuxiaojiang.evaluation.elo import (
    elo_difference,
    expected_score,
    score_rate,
    update_rating,
    wilson_interval,
)
from chuxiaojiang.evaluation.tournament import decide_promotion


def _check_elo() -> None:
    assert expected_score(1500, 1500) == 0.5
    assert elo_difference(0.5) == 0.0
    assert score_rate(1, 0, 0) == 1.0
    low, high = wilson_interval(0.5, 100)
    assert low < 0.5 < high
    assert update_rating(1500, 1500, 1.0) > 1500
    print("Elo 公式 OK")


def _check_openings() -> None:
    for line in OPENING_LINES:
        game = GameState()
        for text in line:
            move = Move.from_iccs(text)
            assert move in game.legal_moves(), (line, text)
            game.make_move(move)
        assert not game.moves or game.fen()
    print(f"开局库 OK：{len(OPENING_LINES)} 条")


def _check_match() -> None:
    first = RandomPlayer("a", seed=1)
    second = RandomPlayer("b", seed=2)
    result = run_match(
        first,
        second,
        games=4,
        openings=OPENING_LINES,
        max_plies=20,
        time_ms=1,
        seed=7,
    )
    assert result.games == 4
    assert result.wins_a + result.wins_b + result.draws == 4
    assert 0.0 <= result.score_rate <= 1.0
    print(f"红黑互换对局 OK：{result.wins_a}W/{result.wins_b}L/{result.draws}D")


def _check_promotion() -> None:
    candidate = RandomPlayer("candidate", seed=3)
    current = RandomPlayer("current", seed=4)
    decision = decide_promotion(
        candidate,
        current,
        openings=OPENING_LINES,
        games=100,
        max_plies=10,
        time_ms=1,
        seed=11,
    )
    assert decision.games == 100
    assert 0.0 <= decision.lower_bound <= decision.upper_bound <= 1.0
    assert decision.promote == (decision.lower_bound > 0.5)
    print(
        f"晋级判定 OK：score={decision.score_rate:.3f} "
        f"CI=[{decision.lower_bound:.3f},{decision.upper_bound:.3f}]"
    )


def main() -> None:
    _check_elo()
    _check_openings()
    _check_match()
    _check_promotion()
    print("Arena PASS")


if __name__ == "__main__":
    main()
