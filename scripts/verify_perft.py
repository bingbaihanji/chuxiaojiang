"""Perft 基准比对与 Make/Unmake 随机一致性自检脚本（不依赖 pytest）。

用法：
    uv run --no-sync python scripts/verify_perft.py --depth 3
"""

import argparse
import random
import sys
import time

from chuxiaojiang.core.game_state import GameResult, GameState
from chuxiaojiang.core.perft import perft
from chuxiaojiang.core.zobrist import compute_key

EXPECTED = {1: 44, 2: 1920, 3: 79666, 4: 3290240}
MAX_PLIES = 200
BOARD_FIELDS = ("squares", "side_to_move", "halfmove_clock", "fullmove_number")
SNAPSHOT_FIELDS = BOARD_FIELDS + (
    "zobrist_key",
    "len(moves)",
    "len(keys)",
    "len(undo_stack)",
)


def _first_diff(fields: tuple[str, ...], before: tuple, after: tuple) -> str | None:
    """返回首个不一致字段的描述（字段名与旧/新值）；全部一致返回 None。"""
    for name, old, new in zip(fields, before, after, strict=True):
        if old != new:
            return f"{name}: {old!r} -> {new!r}"
    return None


def _board_snapshot(game: GameState) -> tuple:
    """捕获棋盘摆放、走子方与计步字段（顺序与 BOARD_FIELDS 对齐）。"""
    board = game.board
    return (
        tuple(board.squares),
        board.side_to_move,
        board.halfmove_clock,
        board.fullmove_number,
    )


def _history_restored(game: GameState) -> bool:
    """Perft 结束后历史必须完全清空，且当前键回到唯一起始键。"""
    return (
        not game.moves
        and not game.check_flags
        and not game.mover_sides
        and not game.undo_stack
        and len(game.keys) == 1
        and game.keys[0] == game.board.zobrist_key
    )


def _assert_zobrist(game: GameState, context: str) -> None:
    """断言 zobrist_key 与按棋盘摆放 + 走子方重算的键一致。"""
    board = game.board
    expected = compute_key(board.squares, board.side_to_move)
    assert board.zobrist_key == expected, (
        f"{context} zobrist_key 与重算键不一致 "
        f"(zobrist_key={board.zobrist_key!r}, compute_key={expected!r})"
    )


def run_perft(depth: int) -> bool:
    """逐层比对初始局面 Perft 基准，任意一层不一致返回 False。

    每层开始前记录棋盘状态快照，结束后校验棋盘与历史完全恢复。
    """
    game = GameState()
    initial = _board_snapshot(game)
    ok = True
    for current in range(1, depth + 1):
        start = time.perf_counter()
        nodes = perft(game, current)
        elapsed = time.perf_counter() - start
        expected = EXPECTED[current]
        passed = nodes == expected
        ok = ok and passed
        print(
            f"perft({current}) = {nodes}  expected={expected}  "
            f"{'PASS' if passed else 'FAIL'}  ({elapsed:.2f}s)",
            flush=True,
        )
        board_diff = _first_diff(BOARD_FIELDS, initial, _board_snapshot(game))
        if not _history_restored(game) or board_diff is not None:
            detail = f"（{board_diff}）" if board_diff else ""
            print(f"perft({current}): FAIL 局面/历史未完全恢复{detail}", flush=True)
            ok = False
            break
    _assert_zobrist(game, f"perft({depth}) 结束")
    return ok


def snapshot(game: GameState) -> tuple:
    """捕获完整可逆状态快照（顺序与 SNAPSHOT_FIELDS 对齐），用于 unmake 后逐项比对。"""
    board = game.board
    return (
        tuple(board.squares),
        board.side_to_move,
        board.halfmove_clock,
        board.fullmove_number,
        board.zobrist_key,
        len(game.moves),
        len(game.keys),
        len(game.undo_stack),
    )


def run_random_consistency(games: int, seed: int) -> bool:
    """随机合法走子，逐步校验 make → unmake 快照完全一致与键同步。"""
    rng = random.Random(seed)
    all_ok = True
    for game_index in range(1, games + 1):
        game = GameState()
        plies = 0
        failed = False
        while plies < MAX_PLIES:
            status = game.game_status()
            if status.result is not GameResult.ONGOING:
                break
            moves = game.legal_moves()
            # game_status 判定 ONGOING 蕴含存在合法着法；为空即规则层契约被破坏。
            assert moves, "game_status 判定 ONGOING 但 legal_moves 为空"
            move = moves[rng.randrange(len(moves))]

            before = snapshot(game)
            game.make_move(move)
            _assert_zobrist(
                game, f"game {game_index} 走子后 (plies={plies}, move={move.iccs()})"
            )
            if game.keys[-1] != game.board.zobrist_key:
                print(
                    f"game {game_index}: FAIL 走子后 keys[-1] 与 zobrist_key 不一致 "
                    f"(plies={plies}, move={move.iccs()}, "
                    f"keys[-1]={game.keys[-1]!r}, zobrist_key={game.board.zobrist_key!r})",
                    flush=True,
                )
                all_ok = False
                failed = True
                break
            game.unmake_move()
            _assert_zobrist(
                game, f"game {game_index} unmake 后 (plies={plies}, move={move.iccs()})"
            )
            diff = _first_diff(SNAPSHOT_FIELDS, before, snapshot(game))
            if diff is not None:
                print(
                    f"game {game_index}: FAIL unmake 后快照与走子前不一致 "
                    f"(plies={plies}, move={move.iccs()}, {diff})",
                    flush=True,
                )
                all_ok = False
                failed = True
                break

            game.make_move(move)
            _assert_zobrist(
                game, f"game {game_index} 重走子后 (plies={plies}, move={move.iccs()})"
            )
            if game.keys[-1] != game.board.zobrist_key:
                print(
                    f"game {game_index}: FAIL 重走子后 keys[-1] 与 zobrist_key 不一致 "
                    f"(plies={plies}, move={move.iccs()}, "
                    f"keys[-1]={game.keys[-1]!r}, zobrist_key={game.board.zobrist_key!r})",
                    flush=True,
                )
                all_ok = False
                failed = True
                break
            plies += 1

        if failed:
            # 失败后棋盘可能停在中间状态；跳过终局打印，避免掩盖原始失败。
            continue
        status = game.game_status()
        print(
            f"game {game_index}: plies={plies} result={status.result.value} "
            f"reason={status.reason or '-'}",
            flush=True,
        )
    if all_ok:
        print(f"make/unmake consistency: PASS (games={games}, seed={seed})")
    else:
        print(f"make/unmake consistency: FAIL (games={games}, seed={seed})")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Perft 基准比对与 Make/Unmake 随机一致性自检"
    )
    parser.add_argument(
        "--depth",
        type=int,
        choices=tuple(EXPECTED),
        default=3,
        help="Perft 深度 1-4（默认 3）",
    )
    parser.add_argument("--games", type=int, default=3, help="随机一致性对局数（默认 3）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games 必须 >= 1")

    ok = run_perft(args.depth)
    ok = run_random_consistency(args.games, args.seed) and ok
    if not ok:
        print("verify_perft FAIL")
        return 1
    print("verify_perft PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
