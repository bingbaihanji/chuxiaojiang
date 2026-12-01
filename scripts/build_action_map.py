"""按全兵种几何并集构建 2086 维 UCCI 动作字典（确定性产物，无时间戳）。"""

import hashlib
import json
from pathlib import Path

from chuxiaojiang.notation.iccs import (
    BOARD_FILES,
    BOARD_RANKS,
    BOARD_SIZE,
    iccs_move,
    mirror_index,
    square_index,
)

ORTH = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHT = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))

PALACE = {(f, r) for r in (0, 1, 2, 7, 8, 9) for f in (3, 4, 5)}
ADVISOR_POINTS = {
    (3, 0), (5, 0), (4, 1), (3, 2), (5, 2),
    (3, 9), (5, 9), (4, 8), (3, 7), (5, 7),
}
ELEPHANT_POINTS = {
    (2, 0), (6, 0), (0, 2), (4, 2), (8, 2), (2, 4), (6, 4),
    (2, 9), (6, 9), (0, 7), (4, 7), (8, 7), (2, 5), (6, 5),
}


def onboard(f: int, r: int) -> bool:
    return 0 <= f < BOARD_FILES and 0 <= r < BOARD_RANKS


def steps(
    sqset: set[tuple[int, int]],
    dirs: tuple[tuple[int, int], ...],
    dist: int = 1,
    within: set[tuple[int, int]] | None = None,
) -> set[tuple[int, int]]:
    out = set()
    for f, r in sqset:
        for df, dr in dirs:
            nf, nr = f + df * dist, r + dr * dist
            if onboard(nf, nr) and (within is None or (nf, nr) in within):
                out.add((square_index(f, r), square_index(nf, nr)))
    return out


def slider(sqset: set[tuple[int, int]]) -> set[tuple[int, int]]:
    out = set()
    for f, r in sqset:
        for df, dr in ORTH:
            nf, nr = f + df, r + dr
            while onboard(nf, nr):
                out.add((square_index(f, r), square_index(nf, nr)))
                nf, nr = nf + df, nr + dr
    return out


def pawn(sqset: set[tuple[int, int]], fwd: int) -> set[tuple[int, int]]:
    out = set()
    for f, r in sqset:
        if onboard(f, r + fwd):
            out.add((square_index(f, r), square_index(f, r + fwd)))
        crossed = (r >= 5) if fwd == 1 else (r <= 4)
        if crossed:
            for nf in (f - 1, f + 1):
                if onboard(nf, r):
                    out.add((square_index(f, r), square_index(nf, r)))
    return out


def build_pairs() -> tuple[set[tuple[int, int]], dict[str, int]]:
    """返回全兵种几何并集及车/马/士/象各自的真实计数。"""
    all90 = [(f, r) for r in range(BOARD_RANKS) for f in range(BOARD_FILES)]
    assert len(all90) == BOARD_SIZE, f"棋盘格点数 {len(all90)} 与 BOARD_SIZE={BOARD_SIZE} 不一致"
    rook = slider(all90)                                  # 车（炮目标集合同构）
    horse = steps(all90, KNIGHT)
    advisor = steps(ADVISOR_POINTS, DIAG, 1, ADVISOR_POINTS)
    elephant = steps(ELEPHANT_POINTS, DIAG, 2, ELEPHANT_POINTS)
    king = steps(PALACE, ORTH, 1, PALACE)
    pawns = (
        pawn([(f, r) for r in range(3, BOARD_RANKS) for f in range(BOARD_FILES)], 1)
        | pawn([(f, r) for r in range(0, 7) for f in range(BOARD_FILES)], -1)
    )
    assert king <= rook, f"帅行棋对 {len(king)} 个未全部包含于车集合 {len(rook)} 个"
    assert pawns <= rook, f"兵行棋对 {len(pawns)} 个未全部包含于车集合 {len(rook)} 个"
    assert len(rook) == 1530, f"车行棋对数量 {len(rook)}，期望 1530"
    assert len(horse) == 508, f"马行棋对数量 {len(horse)}，期望 508"
    assert len(advisor) == 16, f"士行棋对数量 {len(advisor)}，期望 16"
    assert len(elephant) == 32, f"象行棋对数量 {len(elephant)}，期望 32"
    pairs = rook | horse | advisor | elephant
    assert len(pairs) == 2086, f"全兵种几何并集数量 {len(pairs)}，期望 2086"
    assert all(
        (mirror_index(a), mirror_index(b)) in pairs for a, b in pairs
    ), "全兵种几何并集未满足 180° 镜像封闭"
    counts = {
        "rook": len(rook),
        "horse": len(horse),
        "advisor": len(advisor),
        "elephant": len(elephant),
    }
    return pairs, counts


def main() -> None:
    pairs, counts = build_pairs()
    actions = [iccs_move(a, b) for a, b in sorted(pairs)]
    canonical = "\n".join(actions) + "\n"
    sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    out_dir = Path(__file__).resolve().parents[1] / "assets" / "action_map"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "format": "xiangqi-action-v1",
        "coordinate_system": "ICCS",
        "size": len(actions),
        "sha256": sha,
        "actions": actions,
    }
    (out_dir / "actions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "version": 1,
        "format": "xiangqi-action-v1",
        "coordinate_system": "ICCS",
        "size": len(actions),
        "sha256": sha,
        "construction": {
            "rook_pairs": counts["rook"],
            "horse_pairs": counts["horse"],
            "advisor_pairs": counts["advisor"],
            "elephant_pairs": counts["elephant"],
            "note": "帅/兵行棋对为车的子集；并集去重后恰 2086，180° 镜像封闭",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"OK size={len(actions)} sha256={sha}")


if __name__ == "__main__":
    main()
