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

EXPECTED = {1: 44, 2: 1920, 3: 79666, 4: 3290240}
MAX_PLIES = 200


def run_perft(depth: int) -> bool:
    """逐层比对初始局面 Perft 基准，任意一层不一致返回 False。"""
    game = GameState()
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
        if not _history_restored(game):
            print(f"perft({current}): FAIL 局面/历史未完全恢复", flush=True)
            ok = False
            break
    return ok


def _history_restored(game: GameState) -> bool:
    """Perft 结束后局面与历史必须完全回到调用前（空历史、单一起始键）。"""
    return (
        not game.moves
        and not game.check_flags
        and not game.mover_sides
        and not game.undo_stack
        and len(game.keys) == 1
        and game.keys[0] == game.board.zobrist_key
    )


def snapshot(game: GameState) -> tuple:
    """捕获完整可逆状态快照，用于 unmake 后逐项比对。"""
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
        while plies < MAX_PLIES:
            status = game.game_status()
            if status.result is not GameResult.ONGOING:
                break
            moves = game.legal_moves()
            if not moves:
                break
            move = moves[rng.randrange(len(moves))]

            before = snapshot(game)
            game.make_move(move)
            if game.keys[-1] != game.board.zobrist_key:
                print(f"game {game_index}: FAIL 走子后 keys[-1] 与 zobrist_key 不一致", flush=True)
                all_ok = False
                break
            game.unmake_move()
            if snapshot(game) != before:
                print(f"game {game_index}: FAIL unmake 后快照与走子前不一致", flush=True)
                all_ok = False
                break

            game.make_move(move)
            if game.keys[-1] != game.board.zobrist_key:
                print(
                    f"game {game_index}: FAIL 重走子后 keys[-1] 与 zobrist_key 不一致",
                    flush=True,
                )
                all_ok = False
                break
            plies += 1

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
