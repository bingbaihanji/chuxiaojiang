"""阶段 7 自对弈自检：根节点分值、软/硬目标数据、DataLoader 与软目标损失。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from chuxiaojiang.core.fen import START_FEN, parse_fen
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.move_generator import generate_legal
from chuxiaojiang.data.loader import (
    build_dataloader,
    collate_samples,
    dataset_version,
    list_shards,
)
from chuxiaojiang.evaluation.benchmark import build_random_openings, random_opening
from chuxiaojiang.notation.chinese_notation import (
    format_chinese_move,
    format_round_move,
    parse_chinese_move,
)
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.search.search_engine import SearchEngine
from chuxiaojiang.selfplay.config import SelfPlayConfig
from chuxiaojiang.selfplay.selfplay_runner import SelfPlayRunner
from chuxiaojiang.training.losses import LossWeights, compute_loss

ROOT = Path(__file__).resolve().parents[1]


def _check_root_scores() -> None:
    game = GameState(START_FEN)
    result = SearchEngine().search(
        game,
        SearchConfig(
            max_depth=1,
            time_limit_ms=None,
            max_nodes=None,
            transposition_table_mb=2,
            quiescence=False,
            quiescence_max_depth=0,
            policy_ordering=False,
        ),
    )
    assert result.best_move is not None
    assert len(result.move_scores) == len(game.legal_moves()) == 44
    assert result.best_move in {move for move, _score in result.move_scores}
    print(f"根节点分值 OK：{len(result.move_scores)} 个着法")


def _check_chinese_notation() -> None:
    game = GameState(START_FEN)
    red = Move.from_iccs("b2e2")
    assert format_chinese_move(game.board, game.board.side_to_move, red) == "炮八平五"
    assert parse_chinese_move(game.board, game.board.side_to_move, "炮八平五") == red
    game.make_move(red)
    black = Move.from_iccs("b9c7")
    assert format_chinese_move(game.board, game.board.side_to_move, black) == "马2进3"
    assert parse_chinese_move(game.board, game.board.side_to_move, "马2进3") == black
    assert format_round_move(1, 1, "炮八平五") == "第一回合: 红: 炮八平五"
    assert format_round_move(1, -1, "马2进3") == "          黑: 马2进3"

    # 同纵线同兵种两子必须用前/后消歧，并能被解析回原着法。
    board = parse_fen("3k5/9/9/9/9/9/R8/9/9/R3K4 w - - 0 1")
    for text in ("a0a2", "a3a2"):
        move = Move.from_iccs(text)
        assert move in generate_legal(board)
        notation = format_chinese_move(board, board.side_to_move, move)
        assert parse_chinese_move(board, board.side_to_move, notation) == move
    print("中文记谱 OK")


def _check_random_openings() -> None:
    openings = build_random_openings(5, plies=4, seed=123)
    assert len(openings) == 5
    assert len(set(openings)) == 5
    game = GameState()
    for text in random_opening(4, seed=123):
        move = Move.from_iccs(text)
        assert move in game.legal_moves(), f"随机开局非法: {text}"
        game.make_move(move)
    print("随机开局 OK")


def _consume(directory: Path) -> dict[str, int]:
    if not (directory / "manifest.json").is_file():
        raise AssertionError(f"缺少 manifest: {directory}")
    dataset_version(directory)
    counts: dict[str, int] = {}
    for split in ("train", "validation"):
        shards = list_shards(directory, split)
        loader = build_dataloader(
            shards,
            batch_size=8,
            num_workers=0,
            shuffle=False,
            pin_memory=False,
        )
        samples = 0
        for batch in loader:
            samples += int(batch["features"].shape[0])
            assert batch["features"].shape[1:] == (19, 10, 9)
            assert batch["value_valid"].shape == batch["value"].shape
            assert bool(
                ((batch["value_valid"] == 0) | (batch["value_valid"] == 1)).all()
            )
            if "policy_target" in batch:
                assert torch.allclose(
                    batch["policy_target"].sum(dim=1),
                    torch.ones(batch["policy_target"].shape[0]),
                    atol=1e-3,
                )
        counts[split] = samples
    return counts


def _check_generation(target_mode: str, *, mirror: bool = False) -> None:
    config = SelfPlayConfig(
        enabled=True,
        games_per_iteration=2,
        replay_buffer_size=10_000,
        temperature_threshold=2,
        random_opening_plies=2,
        max_plies=5,
        time_limit_ms=5,
        max_depth=2,
        transposition_table_mb=2,
        quiescence=True,
        quiescence_max_depth=1,
        policy_ordering=False,
        mirror_augmentation=mirror,
        target_mode=target_mode,
        target_temperature_cp=100.0,
        validation_fraction=0.5,
        max_samples_per_shard=1000,
    )
    with tempfile.TemporaryDirectory(dir=ROOT / "logs") as temporary:
        output = Path(temporary) / "dataset"
        runner = SelfPlayRunner(
            None,
            config,
            seed=42,
            model_version="hand",
            run_id=f"verify-{target_mode}",
        )
        report = runner.run(output, games=2)
        counts = _consume(output)
        assert report["samples"] > 0
        assert counts["train"] > 0 and counts["validation"] > 0
        if mirror:
            assert report["manifest"]["augmentation"] == "rotate180_swap_color"
        print(
            f"自对弈 {target_mode}{'（镜像）' if mirror else ''} OK："
            f"样本 {report['samples']}，"
            f"train={counts['train']} validation={counts['validation']}"
        )


def _check_mixed_collate() -> None:
    shape = (19, 10, 9)
    hard = {
        "features": torch.zeros(shape),
        "action_id": torch.tensor(7, dtype=torch.long),
        "value": torch.tensor(1.0),
        "value_valid": torch.tensor(1, dtype=torch.long),
        "tier": torch.tensor(0, dtype=torch.long),
    }
    soft_target = torch.zeros(2086)
    soft_target[8] = 0.25
    soft_target[9] = 0.75
    soft = {
        **hard,
        "action_id": torch.tensor(8, dtype=torch.long),
        "policy_target": soft_target,
    }
    batch = collate_samples([hard, soft])
    assert batch["policy_target"].shape == (2, 2086)
    assert torch.allclose(
        batch["policy_target"].sum(dim=1), torch.ones(2), atol=1e-6
    )
    assert float(batch["policy_target"][0, 7]) == 1.0
    print("混合目标 collate OK")


def _check_soft_loss() -> None:
    logits = torch.randn(2, 2086, requires_grad=True)
    target = torch.zeros(2, 2086)
    target[0, 1] = 1.0
    target[1, 2] = 0.5
    target[1, 3] = 0.5
    values = torch.zeros(2)
    valid = torch.ones(2)
    tiers = torch.zeros(2)
    loss = compute_loss(
        logits,
        values,
        torch.tensor([1, 2]),
        torch.zeros(2),
        valid,
        tiers,
        LossWeights(),
        policy_targets=target,
    )
    assert torch.isfinite(loss.total)
    loss.total.backward()
    print("软目标损失 OK")


def main() -> None:
    _check_chinese_notation()
    _check_random_openings()
    _check_root_scores()
    _check_generation("best_move")
    _check_generation("search_score_soft")
    _check_generation("best_move", mirror=True)
    _check_mixed_collate()
    _check_soft_loss()
    print("SelfPlay PASS")


if __name__ == "__main__":
    main()
