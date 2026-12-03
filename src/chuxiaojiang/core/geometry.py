"""预计算的棋盘几何表：射线、走法目标与攻击来源。

搜索热路径每个节点都会重复做坐标换算和边界判断，代价显著。这里在导入时
一次性生成不可变表，供 ``move_generator`` 与 ``rule_validator`` 共用。

本模块只依赖坐标常量与阵营常量，不依赖棋盘/规则模块，避免循环导入。
"""

from chuxiaojiang.core.piece import BLACK, RED
from chuxiaojiang.notation.iccs import BOARD_FILES, BOARD_RANKS, BOARD_SIZE

_ORTHOGONAL_STEPS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL_STEPS: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_HORSE_STEPS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (2, 1),
    (-1, 2),
    (-2, 1),
    (1, -2),
    (2, -1),
    (-1, -2),
    (-2, -1),
)


def _in_board(file: int, rank: int) -> bool:
    return 0 <= file < BOARD_FILES and 0 <= rank < BOARD_RANKS


def _build_orthogonal_rays() -> tuple[tuple[tuple[int, ...], ...], ...]:
    """每个格子的横竖四方向射线（由近到远，不含自身）。"""
    rays: list[tuple[tuple[int, ...], ...]] = []
    for square in range(BOARD_SIZE):
        file, rank = square % BOARD_FILES, square // BOARD_FILES
        per_square: list[tuple[int, ...]] = []
        for step_file, step_rank in _ORTHOGONAL_STEPS:
            ray: list[int] = []
            target_file = file + step_file
            target_rank = rank + step_rank
            while _in_board(target_file, target_rank):
                ray.append(target_rank * BOARD_FILES + target_file)
                target_file += step_file
                target_rank += step_rank
            per_square.append(tuple(ray))
        rays.append(tuple(per_square))
    return tuple(rays)


ORTHOGONAL_RAYS = _build_orthogonal_rays()

# 与目标格同行或同列的全部格子（不含自身）；用于合法性/将军检测的快速筛选。
KING_LINE_SQUARES: tuple[frozenset[int], ...] = tuple(
    frozenset(square for ray in ORTHOGONAL_RAYS[target] for square in ray)
    for target in range(BOARD_SIZE)
)


def _build_king_moves(side: int) -> tuple[tuple[int, ...], ...]:
    ranks = range(0, 3) if side == RED else range(7, 10)
    table: list[tuple[int, ...]] = []
    for square in range(BOARD_SIZE):
        file, rank = square % BOARD_FILES, square // BOARD_FILES
        targets: list[int] = []
        if 3 <= file <= 5 and rank in ranks:
            for step_file, step_rank in _ORTHOGONAL_STEPS:
                target_file = file + step_file
                target_rank = rank + step_rank
                if 3 <= target_file <= 5 and target_rank in ranks:
                    targets.append(target_rank * BOARD_FILES + target_file)
        table.append(tuple(targets))
    return tuple(table)


def _build_advisor_moves(side: int) -> tuple[tuple[int, ...], ...]:
    ranks = range(0, 3) if side == RED else range(7, 10)
    table: list[tuple[int, ...]] = []
    for square in range(BOARD_SIZE):
        file, rank = square % BOARD_FILES, square // BOARD_FILES
        targets: list[int] = []
        if 3 <= file <= 5 and rank in ranks:
            for step_file, step_rank in _DIAGONAL_STEPS:
                target_file = file + step_file
                target_rank = rank + step_rank
                if 3 <= target_file <= 5 and target_rank in ranks:
                    targets.append(target_rank * BOARD_FILES + target_file)
        table.append(tuple(targets))
    return tuple(table)


def _build_elephant_moves(side: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    table: list[tuple[tuple[int, int], ...]] = []
    for square in range(BOARD_SIZE):
        file, rank = square % BOARD_FILES, square // BOARD_FILES
        moves: list[tuple[int, int]] = []
        for step_file, step_rank in _DIAGONAL_STEPS:
            target_file = file + step_file * 2
            target_rank = rank + step_rank * 2
            if not _in_board(target_file, target_rank):
                continue
            # 红相不过河（目标行 <= 4），黑象不过河（目标行 >= 5）
            if side == RED:
                if target_rank > 4:
                    continue
            elif target_rank < 5:
                continue
            eye_file = file + step_file
            eye_rank = rank + step_rank
            moves.append(
                (
                    target_rank * BOARD_FILES + target_file,
                    eye_rank * BOARD_FILES + eye_file,
                )
            )
        table.append(tuple(moves))
    return tuple(table)


def _build_horse_moves() -> tuple[tuple[tuple[int, int], ...], ...]:
    table: list[tuple[tuple[int, int], ...]] = []
    for square in range(BOARD_SIZE):
        file, rank = square % BOARD_FILES, square // BOARD_FILES
        moves: list[tuple[int, int]] = []
        for step_file, step_rank in _HORSE_STEPS:
            target_file = file + step_file
            target_rank = rank + step_rank
            if not _in_board(target_file, target_rank):
                continue
            if abs(step_file) == 2:
                leg_file, leg_rank = file + step_file // 2, rank
            else:
                leg_file, leg_rank = file, rank + step_rank // 2
            moves.append(
                (
                    target_rank * BOARD_FILES + target_file,
                    leg_rank * BOARD_FILES + leg_file,
                )
            )
        table.append(tuple(moves))
    return tuple(table)


def _build_pawn_moves(side: int) -> tuple[tuple[int, ...], ...]:
    forward = 1 if side == RED else -1
    table: list[tuple[int, ...]] = []
    for square in range(BOARD_SIZE):
        file, rank = square % BOARD_FILES, square // BOARD_FILES
        targets: list[int] = []
        target_rank = rank + forward
        if _in_board(file, target_rank):
            targets.append(target_rank * BOARD_FILES + file)
        crossed = rank >= 5 if side == RED else rank <= 4
        if crossed:
            if file > 0:
                targets.append(rank * BOARD_FILES + file - 1)
            if file < BOARD_FILES - 1:
                targets.append(rank * BOARD_FILES + file + 1)
        table.append(tuple(targets))
    return tuple(table)


KING_MOVES = {RED: _build_king_moves(RED), BLACK: _build_king_moves(BLACK)}
ADVISOR_MOVES = {RED: _build_advisor_moves(RED), BLACK: _build_advisor_moves(BLACK)}
ELEPHANT_MOVES = {RED: _build_elephant_moves(RED), BLACK: _build_elephant_moves(BLACK)}
HORSE_MOVES = _build_horse_moves()
PAWN_MOVES = {RED: _build_pawn_moves(RED), BLACK: _build_pawn_moves(BLACK)}


def _build_horse_attackers() -> tuple[tuple[tuple[int, int], ...], ...]:
    """反向索引：能攻击目标格的 (马位, 马腿位)。"""
    sources: list[list[tuple[int, int]]] = [[] for _ in range(BOARD_SIZE)]
    for horse_square, moves in enumerate(HORSE_MOVES):
        for target, leg in moves:
            sources[target].append((horse_square, leg))
    return tuple(tuple(items) for items in sources)


HORSE_ATTACKERS = _build_horse_attackers()

# 只需判断“是否存在马攻击”时的马位集合（马腿另由攻击检测校验）。
HORSE_CHECK_SOURCES: tuple[frozenset[int], ...] = tuple(
    frozenset(horse_square for horse_square, _leg in items) for items in HORSE_ATTACKERS
)

# 能挡住“马攻击目标格”的马腿格集合；移开这些格子上的棋子可能暴露马将。
HORSE_LEG_SQUARES: tuple[frozenset[int], ...] = tuple(
    frozenset(leg for _horse_square, leg in items) for items in HORSE_ATTACKERS
)


def _build_pawn_attack_sources(side: int) -> tuple[tuple[int, ...], ...]:
    """反向索引：side 方的兵/卒能从哪些格子攻击目标格。"""
    sources: list[list[int]] = [[] for _ in range(BOARD_SIZE)]
    for pawn_square, targets in enumerate(PAWN_MOVES[side]):
        for target in targets:
            sources[target].append(pawn_square)
    return tuple(tuple(items) for items in sources)


PAWN_ATTACK_SOURCES = {
    RED: _build_pawn_attack_sources(RED),
    BLACK: _build_pawn_attack_sources(BLACK),
}
