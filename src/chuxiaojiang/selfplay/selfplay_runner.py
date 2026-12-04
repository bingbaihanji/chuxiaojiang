"""自对弈一期生成器：固定开局、搜索对弈、样本收集与数据集落盘。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from chuxiaojiang.evaluation.benchmark import OPENING_LINES, build_random_openings
from chuxiaojiang.network.evaluator import Evaluator
from chuxiaojiang.search.search_engine import SearchEngine
from chuxiaojiang.selfplay.config import SelfPlayConfig
from chuxiaojiang.selfplay.game_runner import SelfPlayGame, SelfPlayGameRunner
from chuxiaojiang.selfplay.sample_collector import SampleCollector, default_action_map_hash


class SelfPlayRunner:
    """使用同一个评估器与搜索配置生成一期自对弈数据集。"""

    def __init__(
        self,
        evaluator: Evaluator | None,
        config: SelfPlayConfig,
        *,
        seed: int = 42,
        model_version: str = "unknown",
        model_sha256: str = "",
        run_id: str = "selfplay",
    ) -> None:
        self.config = config
        self.seed = int(seed)
        engine = SearchEngine(evaluator)
        self.game_runner = SelfPlayGameRunner(
            engine,
            config,
            model_version=model_version,
            model_sha256=model_sha256,
            run_id=run_id,
            seed=seed,
        )

    def run(
        self,
        output_dir: Path,
        *,
        games: int | None = None,
        openings: Sequence[tuple[str, ...]] = OPENING_LINES,
    ) -> dict[str, object]:
        """生成并写出数据集；``openings`` 至少一条，``games`` 至少 2 局。"""
        count = self.config.games_per_iteration if games is None else int(games)
        if count < 2:
            raise ValueError(f"自对弈至少需要 2 局，实际 {count}")
        if not openings:
            raise ValueError("openings 不能为空")

        if self.config.random_opening_plies > 0:
            generated = build_random_openings(
                count,
                plies=self.config.random_opening_plies,
                seed=self.seed,
            )
            if len(generated) < count:
                logger.warning(
                    "随机开局空间不足：需要 {} 条，仅生成 {} 条，将循环使用",
                    count,
                    len(generated),
                )
            effective_openings = generated
        else:
            effective_openings = tuple(openings)
        logger.info(
            "自对弈开始：{} 局，目标={}，时限={}ms，深度={}，随机开局={}手/{}条，"
            "探索前{}手，输出={}",
            count,
            self.config.target_mode,
            self.config.time_limit_ms,
            self.config.max_depth,
            self.config.random_opening_plies,
            len(effective_openings),
            self.config.temperature_threshold,
            output_dir,
        )

        collector = SampleCollector(
            output_dir,
            seed=self.seed,
            validation_fraction=self.config.validation_fraction,
            max_samples_per_shard=self.config.max_samples_per_shard,
            max_buffer_samples=self.config.replay_buffer_size,
            action_map_hash=default_action_map_hash(),
            target_mode=self.config.target_mode,
            model_version=self.game_runner.model_version,
            model_sha256=self.game_runner.model_sha256,
            search_config_version=self.game_runner.search_config_version,
            search_config=self.game_runner.search_config_metadata,
            augmentation=(
                "rotate180_swap_color"
                if self.config.mirror_augmentation
                else "none"
            ),
        )
        outcomes: list[SelfPlayGame] = []
        results: Counter[str] = Counter()
        for index in range(count):
            opening = tuple(effective_openings[index % len(effective_openings)])
            game = self.game_runner.play(opening, game_index=index)
            outcomes.append(game)
            results[game.result] += 1
            split = collector.add_game(game)
            logger.info(
                "自对弈 {}/{}：{} 手，结果={}，样本={}，split={}",
                index + 1,
                count,
                game.plies,
                game.result,
                len(game.samples),
                split,
            )

        manifest = collector.finalize()
        split_reports = manifest["splits"]
        split_counts = {
            split: int(report["games"])
            for split, report in split_reports.items()
            if report["games"]
        }
        logger.info(
            "自对弈完成：{} 局，{} 条样本，分片结果={}，结果={}",
            len(outcomes),
            manifest["sample_count"],
            split_counts,
            dict(sorted(results.items())),
        )
        return {
            "games": len(outcomes),
            "samples": manifest["sample_count"],
            "results": dict(sorted(results.items())),
            "splits": dict(sorted(split_counts.items())),
            "target_mode": self.config.target_mode,
            "random_opening_plies": self.config.random_opening_plies,
            "unique_openings": len({tuple(game.opening) for game in outcomes}),
            "unique_games": len({game.game_id.rsplit("-", 1)[-1] for game in outcomes}),
            "model_version": self.game_runner.model_version,
            "search_config_version": self.game_runner.search_config_version,
            "manifest": manifest,
        }
