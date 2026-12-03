"""进程内引擎 API：局面装载、搜索限额与停止请求。

协议层只依赖本模块的少量方法，不直接操作 ``GameState`` 或搜索内部状态。
引擎本身不负责线程与 I/O，UCCI 适配器负责把同步搜索放到后台线程并处理
``stop`` 命令。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from chuxiaojiang.core.fen import START_FEN
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.network.evaluator import Evaluator
from chuxiaojiang.search.opening_book import OpeningBook
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine, SearchProgress, SearchResult

INFINITE_DEPTH = 64


@dataclass(frozen=True)
class SearchLimits:
    """一次搜索的显式限额。

    ``use_default_time=False`` 时，``time_ms=None`` 表示不设时限；这样
    ``go depth`` / ``go nodes`` 不会被默认时间提前截断。默认实例表示沿用
    引擎的默认搜索配置。
    """

    time_ms: int | None = None
    soft_time_ms: int | None = None
    depth: int | None = None
    nodes: int | None = None
    infinite: bool = False
    use_default_time: bool = True
    ban_moves: tuple[Move, ...] = ()

    def __post_init__(self) -> None:
        if self.time_ms is not None and self.time_ms <= 0:
            raise ValueError(f"time_ms 必须为正: {self.time_ms}")
        if self.soft_time_ms is not None and self.soft_time_ms <= 0:
            raise ValueError(f"soft_time_ms 必须为正: {self.soft_time_ms}")
        if (
            self.time_ms is not None
            and self.soft_time_ms is not None
            and self.soft_time_ms > self.time_ms
        ):
            raise ValueError("soft_time_ms 不得超过 time_ms")
        if self.depth is not None and self.depth <= 0:
            raise ValueError(f"depth 必须为正: {self.depth}")
        if self.nodes is not None and self.nodes <= 0:
            raise ValueError(f"nodes 必须为正: {self.nodes}")
        if self.infinite and self.time_ms is not None:
            raise ValueError("infinite 搜索不能同时设置 time_ms")


class ChessEngine:
    """UCCI/CLI 共用的状态化引擎；不感知协议文本。"""

    def __init__(
        self,
        evaluator: Evaluator | None,
        *,
        search_config: SearchConfig | None = None,
        opening_book: OpeningBook | None = None,
    ) -> None:
        self._search_engine = SearchEngine(evaluator)
        self._search_config = search_config or SearchConfig()
        self._opening_book = opening_book
        self._fen = START_FEN
        self._moves: tuple[str, ...] = ()
        self._stop_event = threading.Event()
        self._result_lock = threading.Lock()
        self._last_result: SearchResult | None = None

    def set_position(
        self,
        fen: str = START_FEN,
        moves: Sequence[str] = (),
    ) -> None:
        """装载局面并回放 ICCS 着法；非法 FEN/着法抛 ``ValueError``。"""
        game = GameState(fen)
        for text in moves:
            move = Move.from_iccs(text)
            if move not in game.legal_moves():
                raise ValueError(f"局面中的着法非法: {text}")
            game.make_move(move)
        self._fen = fen
        self._moves = tuple(moves)
        with self._result_lock:
            self._last_result = None

    def search(
        self,
        limits: SearchLimits | None = None,
        *,
        on_iteration: Callable[[SearchProgress], None] | None = None,
    ) -> SearchResult:
        """在当前局面的副本上搜索；停止请求通过 :meth:`stop` 透传。"""
        effective = limits or SearchLimits()
        game = self._build_game()
        if self._opening_book is not None and len(self._moves) < self._opening_book.max_plies:
            banned = frozenset(effective.ban_moves)
            legal = [move for move in game.legal_moves() if move not in banned]
            if legal:
                book_move = self._opening_book.pick(game.fen(), legal)
                if book_move is not None:
                    result = SearchResult(
                        best_move=book_move,
                        score=0,
                        depth=0,
                        nodes=0,
                        elapsed_ms=0.0,
                        tt_hits=0,
                        fallback=False,
                        pv=(book_move,),
                    )
                    with self._result_lock:
                        self._last_result = result
                    return result
        config = self._config_for(effective)
        result = self._search_engine.search(
            game,
            config,
            should_stop=self._stop_event.is_set,
            banned_moves=effective.ban_moves,
            on_iteration=on_iteration,
        )
        with self._result_lock:
            self._last_result = result
        return result

    def clear_stop(self) -> None:
        """开始新搜索前清除上一次的停止请求；由协议层在 go 前调用。"""
        self._stop_event.clear()

    def stop(self) -> None:
        """请求停止当前搜索；搜索会在下一个节点检查点返回上一完整深度。"""
        self._stop_event.set()

    def set_hash_mb(self, size_mb: int) -> None:
        """设置搜索置换表容量；只影响后续搜索。"""
        if size_mb <= 0:
            raise ValueError(f"Hash 必须为正: {size_mb}")
        self._search_config = replace(
            self._search_config,
            transposition_table_mb=int(size_mb),
        )

    @property
    def last_result(self) -> SearchResult | None:
        with self._result_lock:
            return self._last_result

    def get_best_move(self) -> Move | None:
        """最近一次搜索的最佳着法；尚未搜索时为 None。"""
        result = self.last_result
        return result.best_move if result is not None else None

    @property
    def side_to_move(self) -> int:
        return self._build_game().board.side_to_move

    @property
    def fen(self) -> str:
        """当前完整局面 FEN（含已回放着法）。"""
        return self._build_game().fen()

    def _build_game(self) -> GameState:
        game = GameState(self._fen)
        for text in self._moves:
            move = Move.from_iccs(text)
            if move not in game.legal_moves():
                raise ValueError(f"引擎内部着法非法: {text}")
            game.make_move(move)
        return game

    def _config_for(self, limits: SearchLimits) -> SearchConfig:
        base = self._search_config
        depth = limits.depth if limits.depth is not None else base.max_depth
        if limits.infinite:
            depth = max(depth, INFINITE_DEPTH)
            time_limit_ms = None
            soft_time_limit_ms = None
        elif limits.use_default_time:
            time_limit_ms = base.time_limit_ms
            soft_time_limit_ms = base.soft_time_limit_ms
        else:
            time_limit_ms = limits.time_ms
            soft_time_limit_ms = limits.soft_time_ms
        return replace(
            base,
            max_depth=depth,
            time_limit_ms=time_limit_ms,
            soft_time_limit_ms=soft_time_limit_ms,
            max_nodes=limits.nodes,
        )
