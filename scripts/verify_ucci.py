"""UCCI 引擎自检：引擎 API、停止请求、会话命令与独立进程握手。"""

from __future__ import annotations

import io
import subprocess
import sys
import threading
import time
from pathlib import Path

from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.protocol.engine import ChessEngine, SearchLimits
from chuxiaojiang.protocol.ucci import UcciSession, _parse_go
from chuxiaojiang.search.search_config import SearchConfig

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "current" / "current.pt"


def _check_engine() -> ChessEngine:
    evaluator = TorchEvaluator(CHECKPOINT, device="cpu")
    config = SearchConfig(
        max_depth=2,
        time_limit_ms=100,
        max_nodes=None,
        transposition_table_mb=16,
        quiescence=False,
        quiescence_max_depth=0,
        policy_ordering=False,
    )
    engine = ChessEngine(evaluator, search_config=config)
    engine.set_position(START_FEN, ())
    result = engine.search(SearchLimits(depth=2, use_default_time=False))
    assert result.best_move is not None
    assert result.best_move in GameState(START_FEN).legal_moves()
    assert result.depth >= 1
    print(f"引擎搜索 OK：best={result.best_move.iccs()} depth={result.depth}")
    return engine


def _check_stop(engine: ChessEngine) -> None:
    engine.set_position(START_FEN, ())
    engine.clear_stop()
    holder: dict[str, object] = {}

    def worker() -> None:
        holder["result"] = engine.search(
            SearchLimits(infinite=True, use_default_time=False)
        )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    time.sleep(0.05)
    engine.stop()
    thread.join(timeout=5.0)
    assert not thread.is_alive(), "stop 后搜索线程未退出"
    result = holder.get("result")
    assert result is not None
    assert result.best_move is not None
    print(f"停止搜索 OK：best={result.best_move.iccs()} elapsed={result.elapsed_ms:.1f}ms")


def _check_session(engine: ChessEngine) -> None:
    commands = (
        "ucci\n"
        "isready\n"
        "position startpos\n"
        "banmoves b2b9\n"
        "go depth 2\n"
        "isready\n"
        "quit\n"
    )
    def delayed_commands():
        for command in commands.splitlines():
            yield command + "\n"
            if command.startswith("go "):
                # 真实 GUI 会等待 bestmove；用延时模拟，避免 quit 抢先 stop。
                time.sleep(0.5)

    output = io.StringIO()
    session = UcciSession(
        engine,
        input_stream=delayed_commands(),
        output_stream=output,
    )
    session.run()
    text = output.getvalue()
    assert "ucciok" in text
    assert "readyok" in text
    assert "bestmove " in text
    assert "info depth " in text
    assert "bestmove b2b9" not in text
    assert "unknown command" not in text
    print("UCCI 会话 OK：info 与 banmoves 生效")


def _check_ban_all(engine: ChessEngine) -> None:
    engine.set_position(START_FEN, ())
    banned = tuple(GameState(START_FEN).legal_moves())
    result = engine.search(
        SearchLimits(depth=1, use_default_time=False, ban_moves=banned)
    )
    assert result.best_move is None
    print(f"全部根着法禁用 OK：banned={len(banned)}")


def _check_go_parser() -> None:
    depth_only = _parse_go("go depth 3", side_to_move=1)
    assert depth_only.depth == 3
    assert depth_only.use_default_time is False
    clocks = _parse_go(
        "go wtime 60000 btime 90000 winc 100 binc 100 movestogo 10",
        side_to_move=-1,
    )
    assert clocks.time_ms is not None and clocks.soft_time_ms is not None
    assert clocks.soft_time_ms <= clocks.time_ms
    assert clocks.use_default_time is False
    infinite = _parse_go("go infinite", side_to_move=1)
    assert infinite.infinite is True
    print("go 参数解析 OK")


def _check_process() -> None:
    input_text = "ucci\nisready\nposition startpos\ngo depth 1\nquit\n"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_ucci.py"),
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"UCCI 进程退出码 {completed.returncode}: {completed.stderr[-2000:]}"
        )
    assert "ucciok" in completed.stdout
    assert "readyok" in completed.stdout
    assert "bestmove " in completed.stdout
    print("UCCI 独立进程 OK")


def main() -> None:
    if not CHECKPOINT.is_file():
        raise SystemExit(f"缺少 checkpoint: {CHECKPOINT}")
    engine = _check_engine()
    _check_stop(engine)
    _check_session(engine)
    _check_ban_all(engine)
    _check_go_parser()
    _check_process()
    print("UCCI PASS")


if __name__ == "__main__":
    main()
