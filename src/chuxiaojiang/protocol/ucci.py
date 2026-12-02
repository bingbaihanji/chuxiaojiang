"""UCCI 协议适配器：命令解析、后台搜索与 bestmove 输出。

协议层只负责文本与线程，局面和搜索由 :class:`ChessEngine` 处理；这样
UCCI、CLI 与未来 UCI 兼容层可以复用同一个引擎 API。
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Sequence
from typing import TextIO

from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.move import Move
from chuxiaojiang.protocol.engine import ChessEngine, SearchLimits
from chuxiaojiang.search.constants import MATE_SCORE, MATE_THRESHOLD
from chuxiaojiang.search.search_engine import SearchProgress
from chuxiaojiang.search.time_control import TimeBudget

ENGINE_NAME = "ChuxiaoJiang"
ENGINE_AUTHOR = "ChuxiaoJiang project"


class UcciSession:
    """一条 UCCI 会话；构造后可注入文本流，便于人工/脚本验收。"""

    def __init__(
        self,
        engine: ChessEngine,
        *,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        self.engine = engine
        self._input = input_stream or sys.stdin
        self._output = output_stream or sys.stdout
        self._write_lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._search_thread: threading.Thread | None = None
        self._ban_moves: tuple[Move, ...] = ()

    def run(self) -> None:
        """读取命令直到 quit 或输入结束。"""
        try:
            for raw_line in self._input:
                line = raw_line.strip()
                if not line:
                    continue
                if not self._handle(line):
                    break
        finally:
            self._stop_search(wait=True)

    def _handle(self, line: str) -> bool:
        parts = line.split()
        command = parts[0].lower()
        if command == "ucci":
            self._write(f"id name {ENGINE_NAME}")
            self._write(f"id author {ENGINE_AUTHOR}")
            self._write("ucciok")
        elif command == "id":
            self._write(f"id name {ENGINE_NAME}")
            self._write(f"id author {ENGINE_AUTHOR}")
        elif command == "isready":
            self._write("readyok")
        elif command == "setoption":
            self._setoption(line)
        elif command == "position":
            self._stop_search(wait=True)
            self._ban_moves = ()
            self._position(line)
        elif command == "go":
            self._go(line)
        elif command == "stop":
            self.engine.stop()
        elif command == "quit":
            self._stop_search(wait=True)
            return False
        elif command in ("ponderhit", "debug", "register"):
            pass
        elif command == "banmoves":
            parsed = _parse_banmoves(line, self._write)
            if parsed is not None:
                self._ban_moves = parsed
        else:
            self._write(f"info string unknown command: {line}")
        return True

    def _write(self, text: str) -> None:
        with self._write_lock:
            print(text, file=self._output, flush=True)

    def _setoption(self, line: str) -> None:
        rest = line[len("setoption") :].strip()
        if not rest.lower().startswith("name "):
            self._write("info string setoption 缺少 name")
            return
        payload = rest[5:]
        name, value = payload, ""
        marker = " value "
        if marker in payload.lower():
            index = payload.lower().index(marker)
            name = payload[:index].strip()
            value = payload[index + len(marker) :].strip()
        if name.lower() == "hash":
            try:
                self.engine.set_hash_mb(int(value))
            except (TypeError, ValueError) as exc:
                self._write(f"info string Hash 设置失败: {exc}")
        elif name.lower() == "threads":
            self._write("info string Threads 仅支持 1（Python 引擎单线程）")
        elif name.lower() == "usenn":
            if value.lower() in ("false", "0", "off"):
                self._write("info string UseNN=false 尚未支持")
        elif name.lower() == "model":
            self._write("info string Model 需通过启动参数 --checkpoint 指定")
        else:
            self._write(f"info string 未识别选项: {name}")

    def _position(self, line: str) -> None:
        payload = line[len("position") :].strip()
        if not payload:
            self._write("info string position 缺少参数")
            return
        tokens = payload.split()
        index = 0
        if tokens[0].lower() == "startpos":
            fen = START_FEN
            index = 1
        elif tokens[0].lower() == "fen":
            try:
                moves_index = next(
                    i for i, token in enumerate(tokens) if token.lower() == "moves"
                )
            except StopIteration:
                moves_index = len(tokens)
            fen = " ".join(tokens[1:moves_index])
            index = moves_index
            if not fen:
                self._write("info string position fen 缺少 FEN")
                return
        else:
            self._write("info string position 必须以 startpos 或 fen 开头")
            return

        moves: list[str] = []
        if index < len(tokens) and tokens[index].lower() == "moves":
            moves = tokens[index + 1 :]
        try:
            self.engine.set_position(fen, moves)
        except ValueError as exc:
            self._write(f"info string position 非法: {exc}")

    def _go(self, line: str) -> None:
        try:
            limits = _parse_go(
                line,
                side_to_move=self.engine.side_to_move,
                ban_moves=self._ban_moves,
            )
        except ValueError as exc:
            self._write(f"info string go 参数非法: {exc}")
            return
        self._stop_search(wait=True)
        self.engine.clear_stop()
        thread = threading.Thread(
            target=self._search_worker,
            args=(limits,),
            name="ucci-search",
            daemon=True,
        )
        with self._thread_lock:
            self._search_thread = thread
        thread.start()

    def _search_worker(self, limits: SearchLimits) -> None:
        try:
            result = self.engine.search(
                limits,
                on_iteration=self._write_info,
            )
            move = result.best_move
            self._write(f"bestmove {move.iccs() if move is not None else '0000'}")
        except Exception as exc:  # 引擎异常必须转成 bestmove，避免 GUI 挂死
            self._write(f"info string search error: {exc}")
            self._write("bestmove 0000")
        finally:
            with self._thread_lock:
                if self._search_thread is threading.current_thread():
                    self._search_thread = None

    def _write_info(self, progress: SearchProgress) -> None:
        self._write(_format_info(progress))

    def _stop_search(self, *, wait: bool) -> None:
        with self._thread_lock:
            thread = self._search_thread
        if thread is None:
            return
        self.engine.stop()
        if wait:
            thread.join(timeout=5.0)


def _parse_banmoves(
    line: str,
    write: Callable[[str], None],
) -> tuple[Move, ...] | None:
    """解析 banmoves；空参数表示清空禁用列表，非法着法返回 None。"""
    tokens = line.split()[1:]
    if not tokens:
        return ()
    try:
        return tuple(Move.from_iccs(token) for token in tokens)
    except ValueError as exc:
        write(f"info string banmoves 非法: {exc}")
        return None


def _format_info(progress: SearchProgress) -> str:
    """把一层搜索进度格式化为 UCCI info 行。"""
    score = progress.score
    if abs(score) >= MATE_THRESHOLD:
        plies = max(0, MATE_SCORE - abs(score))
        mate_moves = max(1, (plies + 1) // 2)
        signed = mate_moves if score > 0 else -mate_moves
        score_text = f"mate {signed}"
    else:
        score_text = f"cp {score}"
    elapsed_ms = max(progress.elapsed_ms, 1e-6)
    nps = int(progress.nodes * 1000.0 / elapsed_ms)
    text = (
        f"info depth {progress.depth} score {score_text} "
        f"nodes {progress.nodes} nps {nps} time {int(round(progress.elapsed_ms))}"
    )
    if progress.pv:
        text += " pv " + " ".join(move.iccs() for move in progress.pv)
    return text


def _parse_go(
    line: str,
    *,
    side_to_move: int,
    ban_moves: Sequence[Move] = (),
) -> SearchLimits:
    """解析 UCCI go 参数；未知参数尽量跳过，不把 GUI 挂死。"""
    tokens = line.split()[1:]
    time_ms: int | None = None
    soft_time_ms: int | None = None
    wtime: int | None = None
    btime: int | None = None
    winc = 0
    binc = 0
    movestogo = 0
    depth: int | None = None
    nodes: int | None = None
    infinite = False
    specified = False
    index = 0
    while index < len(tokens):
        token = tokens[index].lower()
        if token in ("time", "movetime", "wtime", "btime", "depth", "nodes"):
            if index + 1 >= len(tokens):
                raise ValueError(f"{token} 缺少数值")
            value = int(tokens[index + 1])
            if value <= 0:
                raise ValueError(f"{token} 必须为正: {value}")
            if token == "wtime":
                wtime = value
            elif token == "btime":
                btime = value
            elif token == "depth":
                depth = value
            elif token == "nodes":
                nodes = value
            else:
                time_ms = value
            specified = True
            index += 2
            continue
        if token in ("winc", "binc", "movestogo"):
            if index + 1 >= len(tokens):
                raise ValueError(f"{token} 缺少数值")
            value = int(tokens[index + 1])
            if value < 0:
                raise ValueError(f"{token} 不得为负: {value}")
            if token == "winc":
                winc = value
            elif token == "binc":
                binc = value
            else:
                movestogo = value
            index += 2
            continue
        if token == "infinite":
            infinite = True
            specified = True
            index += 1
            continue
        if token == "ponder":
            index += 1
            continue
        index += 1

    if time_ms is None and (wtime is not None or btime is not None):
        remaining = wtime if side_to_move > 0 else btime
        if remaining is None:
            raise ValueError("go 缺少当前走子方的 wtime/btime")
        increment = winc if side_to_move > 0 else binc
        soft_time_ms, time_ms = TimeBudget(
            remaining_ms=remaining,
            increment_ms=increment,
            moves_to_go=movestogo,
        ).allocate()
    if time_ms is not None:
        specified = True
    return SearchLimits(
        time_ms=time_ms,
        soft_time_ms=soft_time_ms,
        depth=depth,
        nodes=nodes,
        infinite=infinite,
        use_default_time=not specified,
        ban_moves=tuple(ban_moves),
    )


def configure_console() -> None:
    """Windows 控制台统一 UTF-8；UCCI 输出本身为 ASCII。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def run_stdio(engine: ChessEngine) -> None:
    """以标准输入/输出运行 UCCI 会话。"""
    configure_console()
    UcciSession(engine).run()
