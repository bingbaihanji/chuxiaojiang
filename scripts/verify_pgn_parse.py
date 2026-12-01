"""PGN 解析自检：联网目录 5 个 PGN 全部解析、逐手回放合法、结果规范化。"""

from __future__ import annotations

import sys
from pathlib import Path

from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.data.game_record import GameRecord
from chuxiaojiang.data.parsers.pgn import parse_pgn_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUAL_ROOT = PROJECT_ROOT / "data" / "chessmanual"
PGN_DIR = MANUAL_ROOT / "联网"
EXPECTED_FILES = 5
VALID_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})

_FAILURES: list[str] = []


def _replay(record: GameRecord) -> str:
    """回放记录全部着法，返回空串表示全部合法，否则返回失败原因。"""
    game = GameState(record.initial_fen)
    for ply, iccs in enumerate(record.moves, start=1):
        try:
            move = Move.from_iccs(iccs)
        except ValueError as exc:
            return f"第 {ply} 手 ICCS 非法: {iccs!r}（{exc}）"
        if not game.is_legal(move):
            return f"第 {ply} 手不是当前局面合法着法: {iccs}"
        game.make_move(move)
    return ""


def _validate_record(record: GameRecord, label: str) -> list[str]:
    """校验单局字段与回放合法性，返回问题列表（空表示通过）。"""
    problems: list[str] = []
    if record.format != "pgn":
        problems.append(f"{label} format 应为 'pgn'，实际 {record.format!r}")
    if record.source != "联网":
        problems.append(f"{label} source 应为 '联网'，实际 {record.source!r}")
    if not record.file_path.endswith(".pgn"):
        problems.append(f"{label} file_path 不是 .pgn 相对路径: {record.file_path!r}")
    if record.result not in VALID_RESULTS:
        problems.append(f"{label} result 不在允许集合内: {record.result!r}")
    if not record.moves:
        problems.append(f"{label} 无任何着法")
    try:
        replay_reason = _replay(record)
    except ValueError as exc:
        replay_reason = f"回放异常：{exc}"
    if replay_reason:
        problems.append(f"{label} 回放失败：{replay_reason}")
    return problems


def main() -> int:
    files = sorted(PGN_DIR.glob("*.pgn"))
    print(f"扫描目录: {PGN_DIR.as_posix()}")
    if len(files) != EXPECTED_FILES:
        _FAILURES.append(f"PGN 文件数应为 {EXPECTED_FILES}，实际 {len(files)}")
        print(f"FAIL  PGN 文件数为 {EXPECTED_FILES}，实际 {len(files)}")

    ok_files = 0
    total_games = 0
    total_plies = 0
    for path in files:
        try:
            records = parse_pgn_file(path, root=MANUAL_ROOT, source="联网")
        except Exception as exc:  # 自检脚本需汇总全部失败而非中断
            _FAILURES.append(f"{path.name}: {exc}")
            print(f"FAIL  {path.name} 解析异常：{exc}")
            continue

        problems: list[str] = []
        for index, record in enumerate(records, start=1):
            problems.extend(_validate_record(record, f"{path.name} 第 {index} 局"))

        games = len(records)
        plies = sum(len(record.moves) for record in records)
        total_games += games
        total_plies += plies
        results = ",".join(record.result for record in records)
        status = "PASS" if not problems else "FAIL"
        print(f"{status}  {path.name} games={games} plies={plies} results={results}")
        if problems:
            _FAILURES.append(path.name)
            for problem in problems:
                print(f"      {problem}")
        else:
            ok_files += 1

    print(
        f"\n汇总：文件 {ok_files}/{len(files)} 成功，对局 {total_games}，总手数 {total_plies}"
    )
    if _FAILURES:
        print(f"PGN 解析 FAIL（{len(_FAILURES)} 项失败）")
        return 1
    print("PGN 解析 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
