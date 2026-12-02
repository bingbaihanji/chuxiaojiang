"""对弈竞技场：固定开局、红黑互换与多局计分。"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move


class Player(Protocol):
    """竞技场玩家接口。"""

    name: str

    def choose_move(self, game: GameState, time_ms: int) -> Move | None:
        """返回当前局面的着法；无着法返回 None。"""
        ...


@dataclass(frozen=True)
class GameOutcome:
    """单局结果。"""

    red_player: str
    black_player: str
    opening: tuple[str, ...]
    result: str  # "red_win" / "black_win" / "draw"
    plies: int
    reason: str


@dataclass(frozen=True)
class MatchResult:
    """多局对局统计；A 为 player_a。"""

    player_a: str
    player_b: str
    games: int
    wins_a: int
    wins_b: int
    draws: int

    @property
    def score_rate(self) -> float:
        return (self.wins_a + 0.5 * self.draws) / self.games

    def as_dict(self) -> dict[str, object]:
        return {
            "player_a": self.player_a,
            "player_b": self.player_b,
            "games": self.games,
            "wins_a": self.wins_a,
            "wins_b": self.wins_b,
            "draws": self.draws,
            "score_rate": self.score_rate,
        }


def _result_text(status_result: GameResult) -> str:
    if status_result == GameResult.RED_WIN:
        return "red_win"
    if status_result == GameResult.BLACK_WIN:
        return "black_win"
    return "draw"


def play_game(
    red_player: Player,
    black_player: Player,
    opening: Sequence[str] = (),
    *,
    max_plies: int = 120,
    time_ms: int = 100,
) -> GameOutcome:
    """执行一局；开局非法/玩家给出非法着法抛 ValueError。"""
    if max_plies <= 0 or time_ms <= 0:
        raise ValueError(f"max_plies/time_ms 必须为正: {max_plies}/{time_ms}")
    game = GameState()
    for text in opening:
        move = Move.from_iccs(text)
        if move not in game.legal_moves():
            raise ValueError(f"固定开局着法非法: {text}")
        game.make_move(move)

    while len(game.moves) < max_plies:
        status = game.game_status()
        if status.result != GameResult.ONGOING:
            return GameOutcome(
                red_player.name,
                black_player.name,
                tuple(opening),
                _result_text(status.result),
                len(game.moves),
                status.reason or "terminal",
            )
        player = red_player if game.board.side_to_move > 0 else black_player
        move = player.choose_move(game, time_ms)
        if move is None:
            break
        if move not in game.legal_moves():
            raise ValueError(f"玩家 {player.name} 返回非法着法: {move.iccs()}")
        game.make_move(move)

    status = game.game_status()
    if status.result == GameResult.ONGOING:
        return GameOutcome(
            red_player.name,
            black_player.name,
            tuple(opening),
            "draw",
            len(game.moves),
            "max_plies",
        )
    return GameOutcome(
        red_player.name,
        black_player.name,
        tuple(opening),
        _result_text(status.result),
        len(game.moves),
        status.reason or "terminal",
    )


def run_match(
    player_a: Player,
    player_b: Player,
    *,
    games: int,
    openings: Sequence[Sequence[str]],
    max_plies: int = 120,
    time_ms: int = 100,
    seed: int = 42,
) -> MatchResult:
    """按固定开局与红黑互换执行 games 局，随机化对局顺序。"""
    if games <= 0:
        raise ValueError(f"games 必须为正: {games}")
    if not openings:
        raise ValueError("openings 不能为空")
    specs: list[tuple[tuple[str, ...], bool]] = []
    while len(specs) < games:
        for opening in openings:
            for a_is_red in (True, False):
                if len(specs) >= games:
                    break
                specs.append((tuple(opening), a_is_red))
            if len(specs) >= games:
                break
    random.Random(seed).shuffle(specs)

    wins_a = wins_b = draws = 0
    for opening, a_is_red in specs:
        if a_is_red:
            outcome = play_game(
                player_a, player_b, opening, max_plies=max_plies, time_ms=time_ms
            )
        else:
            outcome = play_game(
                player_b, player_a, opening, max_plies=max_plies, time_ms=time_ms
            )
        if outcome.result == "draw":
            draws += 1
        elif (outcome.result == "red_win") == a_is_red:
            wins_a += 1
        else:
            wins_b += 1

    return MatchResult(
        player_a=player_a.name,
        player_b=player_b.name,
        games=games,
        wins_a=wins_a,
        wins_b=wins_b,
        draws=draws,
    )
