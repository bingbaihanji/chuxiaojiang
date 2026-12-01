"""GameRecord 逐手回放合法性校验、结果一致性标记与异常记录隔离。

纯逻辑实现、无 I/O：校验器只依赖规则引擎回放，不读文件、不写日志。
非法记录由 ``filter_valid_records`` 隔离，调用方可统计隔离原因。
"""

from collections.abc import Iterable
from dataclasses import dataclass

from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.piece import BLACK, RED
from chuxiaojiang.data.game_record import GameRecord, normalize_result


@dataclass(frozen=True)
class ValidationResult:
    """单局校验结果；``ok=False`` 时 ``failure_ply`` 为首个失败手（0-based）。"""

    ok: bool
    reason: str  # "" / "bad_fen" / "illegal_move" / "result_conflict"
    failure_ply: int = 0
    final_status: str = ""  # 回放终局 reason（checkmate/stalemate/threefold_repetition/...）
    winner: int = 0  # +1 红胜 / -1 黑胜 / 0 和或未知
    result_consistent: bool = False


_WINNER_BY_OUTCOME = {
    GameResult.RED_WIN: RED,
    GameResult.BLACK_WIN: BLACK,
    GameResult.DRAW: 0,
    GameResult.ONGOING: 0,
}
_RESULT_BY_OUTCOME = {
    GameResult.RED_WIN: "1-0",
    GameResult.BLACK_WIN: "0-1",
    GameResult.DRAW: "1/2-1/2",
}


def validate_game(record: GameRecord) -> ValidationResult:
    """解析初始 FEN 并逐手回放，最后用规则终局核对记录结果。

    逐手断言 ICCS 着法属于当前 ``legal_moves()``，任一手失败即返回
    ``ok=False`` 与失败手号；回放终局与记录结果不一致时仅标记
    ``result_consistent=False`` 与 ``reason="result_conflict"``，记录不作废。
    """
    try:
        game = GameState(record.initial_fen)
    except ValueError:
        return ValidationResult(ok=False, reason="bad_fen")

    for ply, move_text in enumerate(record.moves):
        try:
            move = Move.from_iccs(move_text)
        except ValueError:
            return ValidationResult(ok=False, reason="illegal_move", failure_ply=ply)
        if not game.is_legal(move):
            return ValidationResult(ok=False, reason="illegal_move", failure_ply=ply)
        game.make_move(move)

    status = game.game_status()
    winner = _WINNER_BY_OUTCOME[status.result]
    expected_result = _RESULT_BY_OUTCOME.get(status.result) if status.reason else None
    recorded_result = normalize_result(record.result)
    reason = ""
    result_consistent = False
    if expected_result is not None and recorded_result != "*":
        result_consistent = recorded_result == expected_result
        if not result_consistent:
            reason = "result_conflict"

    return ValidationResult(
        ok=True,
        reason=reason,
        final_status=status.reason,
        winner=winner,
        result_consistent=result_consistent,
    )


def filter_valid_records(
    records: Iterable[GameRecord],
) -> tuple[list[GameRecord], list[tuple[GameRecord, ValidationResult]]]:
    """返回 ``(通过记录, [(隔离记录, 校验结果), ...])``，供数据管道统计。"""
    passed: list[GameRecord] = []
    isolated: list[tuple[GameRecord, ValidationResult]] = []
    for record in records:
        result = validate_game(record)
        if result.ok:
            passed.append(record)
        else:
            isolated.append((record, result))
    return passed, isolated
