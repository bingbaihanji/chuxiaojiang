"""棋谱开局库：按局面键查候选着法，供 UCCI 引擎开局阶段使用。"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

from chuxiaojiang.core.move import Move


class OpeningBook:
    """从棋谱统计出的轻量开局库；同一局面按出现次数加权选子。"""

    def __init__(self, path: Path, *, rng: random.Random | None = None) -> None:
        self.path = Path(path)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError(f"开局库版本非法: {self.path}")
        self.max_plies = int(payload.get("max_plies", 0))
        raw = payload.get("positions")
        if not isinstance(raw, dict):
            raise ValueError(f"开局库 positions 非法: {self.path}")
        self._positions: dict[str, dict[Move, int]] = {}
        for key, moves in raw.items():
            if not isinstance(key, str) or not isinstance(moves, dict):
                continue
            parsed: dict[Move, int] = {}
            for text, count in moves.items():
                try:
                    move = Move.from_iccs(str(text))
                    weight = int(count)
                except (TypeError, ValueError):
                    continue
                if weight > 0:
                    parsed[move] = weight
            if parsed:
                self._positions[key] = parsed
        self._rng = rng or random.Random()

    @property
    def positions(self) -> int:
        return len(self._positions)

    def pick(self, fen: str, legal_moves: Sequence[Move]) -> Move | None:
        """返回当前局面的开局库着法；只在合法着法中按权重采样。"""
        key = " ".join(fen.split()[:2])
        moves = self._positions.get(key)
        if not moves:
            return None
        legal = [move for move in legal_moves if move in moves]
        if not legal:
            return None
        weights = [moves[move] for move in legal]
        return self._rng.choices(legal, weights=weights, k=1)[0]
