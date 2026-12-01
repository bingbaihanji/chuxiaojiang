"""按全兵种几何并集构建 2086 维 UCCI 动作字典（确定性产物，无时间戳）。"""

import hashlib
import json
from pathlib import Path

W, H = 9, 10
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
    return 0 <= f < W and 0 <= r < H


def idx(f: int, r: int) -> int:
    return r * W + f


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
                out.add((idx(f, r), idx(nf, nr)))
    return out


def slider(sqset: set[tuple[int, int]]) -> set[tuple[int, int]]:
    out = set()
    for f, r in sqset:
        for df, dr in ORTH:
            nf, nr = f + df, r + dr
            while onboard(nf, nr):
                out.add((idx(f, r), idx(nf, nr)))
                nf, nr = nf + df, nr + dr
    return out


def pawn(sqset: set[tuple[int, int]], fwd: int) -> set[tuple[int, int]]:
    out = set()
    for f, r in sqset:
        if onboard(f, r + fwd):
            out.add((idx(f, r), idx(f, r + fwd)))
        crossed = (r >= 5) if fwd == 1 else (r <= 4)
        if crossed:
            for nf in (f - 1, f + 1):
                if onboard(nf, r):
                    out.add((idx(f, r), idx(nf, r)))
    return out


def build_pairs() -> set[tuple[int, int]]:
    all90 = [(f, r) for r in range(H) for f in range(W)]
    rook = slider(all90)                                  # 车（炮目标集合同构）
    horse = steps(all90, KNIGHT)
    advisor = steps(ADVISOR_POINTS, DIAG, 1, ADVISOR_POINTS)
    elephant = steps(ELEPHANT_POINTS, DIAG, 2, ELEPHANT_POINTS)
    king = steps(PALACE, ORTH, 1, PALACE)
    pawns = (pawn([(f, r) for r in range(3, 10) for f in range(W)], 1)
             | pawn([(f, r) for r in range(0, 7) for f in range(W)], -1))
    assert king <= rook and pawns <= rook
    pairs = rook | horse | advisor | elephant
    assert len(rook) == 1530 and len(horse) == 508
    assert len(advisor) == 16 and len(elephant) == 32
    assert len(pairs) == 2086
    assert all((89 - a, 89 - b) in pairs for a, b in pairs)   # 180° 镜像封闭
    return pairs


def main() -> None:
    from chuxiaojiang.notation.iccs import iccs_move

    pairs = build_pairs()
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
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "version": 1,
        "format": "xiangqi-action-v1",
        "coordinate_system": "ICCS",
        "size": len(actions),
        "sha256": sha,
        "construction": {
            "rook_pairs": len(slider([(f, r) for r in range(H) for f in range(W)])),
            "horse_pairs": 508, "advisor_pairs": 16, "elephant_pairs": 32,
            "note": "帅/兵行棋对为车的子集；并集去重后恰 2086，180° 镜像封闭",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"OK size={len(actions)} sha256={sha}")


if __name__ == "__main__":
    main()
