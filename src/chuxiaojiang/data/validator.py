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
    """单局校验结果。

    ``reason`` 取值集合：

    - ``""``：通过且无异常；
    - ``"bad_fen"``：初始 FEN 无法解析（语法错误）；
    - ``"bad_position"``：局面非法，回放/终局阶段的 core 调用抛 ValueError
      （如缺帅/将、无法生成合法着法），记录应隔离；
    - ``"illegal_move"``：着法不是合法 ICCS 或不在当前 ``legal_moves()`` 中；
    - ``"result_conflict"``：记录结果与规则终局不一致，记录仍算通过、仅标记。

    ``failure_ply`` 仅在 ``reason="illegal_move"`` 时指向首个非法着法（0-based）；
    ``bad_fen``/``bad_position`` 没有可归属的失败手，恒为 0。

    ``result_consistent`` 仅在“记录结果已知且回放到达规则终局”时有意义：
    True 表示记录结果与终局胜负/和棋一致；False 既可能是结果冲突
    （此时 ``reason="result_conflict"``），也可能只是无法验证（记录为 ``"*"``、
    终局仍在进行，或结果是已知标签但回放未走到终局）。
    """

    ok: bool
    reason: str  # "" / "bad_fen" / "bad_position" / "illegal_move" / "result_conflict"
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

    reason 取值见 ``ValidationResult``。初始 FEN 解析失败返回 ``"bad_fen"``；
    回放/终局阶段的 core 调用抛 ValueError（如局面缺帅/将）返回
    ``"bad_position"``；着法非法返回 ``"illegal_move"`` 与失败手号。
    回放终局与记录结果不一致时仅标记 ``result_consistent=False`` 与
    ``reason="result_conflict"``，记录不作废。
    """
    try:
        game = GameState(record.initial_fen)
    except ValueError:
        return ValidationResult(ok=False, reason="bad_fen")

    try:
        for ply, move_text in enumerate(record.moves):
            try:
                move = Move.from_iccs(move_text)
            except ValueError:
                return ValidationResult(ok=False, reason="illegal_move", failure_ply=ply)
            if not game.is_legal(move):
                return ValidationResult(ok=False, reason="illegal_move", failure_ply=ply)
            game.make_move(move)
        status = game.game_status()
    except ValueError:
        return ValidationResult(ok=False, reason="bad_position")

    winner = _WINNER_BY_OUTCOME[status.result]
    expected_result = _RESULT_BY_OUTCOME.get(status.result)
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
    """逐局校验并返回 ``(通过记录, 隔离列表)``。

    隔离列表每项为 ``(record, ValidationResult)``，``reason`` 标明
    ``"bad_fen"``/``"bad_position"``/``"illegal_move"``；结果冲突记录
    （``ok=True``、``reason="result_conflict"``）仍留在通过记录中。
    校验器内的 core ValueError 已被 ``validate_game`` 吸收为隔离结果，
    因此本函数不会因单条坏记录中断整批处理。
    """
    passed: list[GameRecord] = []
    isolated: list[tuple[GameRecord, ValidationResult]] = []
    for record in records:
        result = validate_game(record)
        if result.ok:
            passed.append(record)
        else:
            isolated.append((record, result))
    return passed, isolated
