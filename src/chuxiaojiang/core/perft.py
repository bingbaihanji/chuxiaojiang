"""Perft：指定深度下合法着法叶节点的计数。"""

from chuxiaojiang.core.game_state import GameState


def perft(game: GameState, depth: int) -> int:
    """统计自当前局面起 depth 手的合法着法叶节点数；depth 0 记为 1。"""
    if depth < 0:
        raise ValueError(f"perft 深度不能为负: {depth!r}")
    if depth == 0:
        return 1
    moves = game.legal_moves()
    if depth == 1:
        return len(moves)
    total = 0
    for move in moves:
        game.make_move(move)
        total += perft(game, depth - 1)
        game.unmake_move()
    return total
