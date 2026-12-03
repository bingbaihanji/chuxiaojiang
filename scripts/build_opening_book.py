"""从 CBL/PGN 棋谱统计开局库：局面键 → 候选着法及出现次数。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from chuxiaojiang.cli.convert_data import _parse_records
from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.data.dataset import dedupe_records
from chuxiaojiang.data.validator import filter_valid_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "chessmanual"
DEFAULT_OUTPUT = ROOT / "assets" / "opening_book.json"


def _key(fen: str) -> str:
    return " ".join(fen.split()[:2])


def build_book(
    records: list,
    *,
    max_plies: int,
    min_count: int,
    top_moves: int,
) -> dict[str, object]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    scanned = 0
    for record in records:
        game = GameState(record.initial_fen)
        scanned += 1
        for ply, text in enumerate(record.moves):
            if ply >= max_plies or game.game_status().result != GameResult.ONGOING:
                break
            try:
                move = Move.from_iccs(text)
            except ValueError:
                break
            if move not in game.legal_moves():
                break
            key = _key(game.fen())
            counts[key][move.iccs()] += 1
            game.make_move(move)

    positions: dict[str, dict[str, int]] = {}
    for key, moves in counts.items():
        total = sum(moves.values())
        if total < min_count:
            continue
        ordered = sorted(moves.items(), key=lambda item: (-item[1], item[0]))
        positions[key] = dict(ordered[:top_moves])
    return {
        "version": 1,
        "max_plies": max_plies,
        "min_count": min_count,
        "top_moves": top_moves,
        "source_records": scanned,
        "positions": positions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建棋谱开局库")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-plies", type=int, default=16)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--top-moves", type=int, default=8)
    args = parser.parse_args()
    if args.max_plies <= 0 or args.min_count <= 0 or args.top_moves <= 0:
        raise SystemExit("max-plies/min-count/top-moves 必须为正")
    records, failures = _parse_records(args.input.resolve())
    valid, rejected = filter_valid_records(records)
    unique, _stats = dedupe_records(valid)
    print(
        f"解析 {len(records)} 局，校验通过 {len(valid)} 局，"
        f"去重后 {len(unique)} 局，失败文件 {len(failures)} 个，隔离 {len(rejected)} 局"
    )
    payload = build_book(
        unique,
        max_plies=args.max_plies,
        min_count=args.min_count,
        top_moves=args.top_moves,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(
        f"开局库写出: {output}，局面 {len(payload['positions'])} 个，"
        f"大小 {output.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
