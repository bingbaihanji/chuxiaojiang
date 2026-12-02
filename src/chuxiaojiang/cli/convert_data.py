"""端到端数据管道入口：扫描棋谱 → 回放校验 → 内容去重 → 样本构建 → NPZ 分片与 manifest。"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.codec.feature_codec import FeatureCodec
from chuxiaojiang.data.dataset import SplitConfig, build_dataset, dedupe_records
from chuxiaojiang.data.parsers.cbl import scan_cbl_directory
from chuxiaojiang.data.parsers.pgn import PgnParseError, parse_pgn_file
from chuxiaojiang.data.validator import filter_valid_records

DEFAULT_INPUT = Path("data/chessmanual")
DEFAULT_OUTPUT = Path("datasets/processed")
DEFAULT_CONFIG = Path("configs/default.yaml")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chuxiaojiang.cli.convert_data",
        description="把 CBL/PGN 棋谱转换为按局划分、带 180° 增强的训练数据集。",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="棋谱根目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="数据集输出目录")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML 配置路径")
    parser.add_argument("--seed", type=int, default=None, help="覆盖配置中的随机种子")
    parser.add_argument(
        "--max-samples-per-shard",
        type=int,
        default=50000,
        help="单个 NPZ 分片的最大样本数",
    )
    return parser


def _load_split_config(
    path: Path, *, seed_override: int | None, max_samples_per_shard: int
) -> tuple[SplitConfig, dict]:
    """读取 YAML 的 project.seed 与 data.split，返回划分配置与 data 段。"""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"配置文件顶层必须为映射：{path}")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError(f"配置文件缺少 data 段：{path}")
    split = data.get("split")
    if not isinstance(split, dict):
        raise ValueError(f"配置文件缺少 data.split 段：{path}")
    project = payload.get("project") or {}
    if not isinstance(project, dict):
        raise ValueError(f"配置文件 project 段非法：{path}")

    seed = seed_override if seed_override is not None else int(project.get("seed", 42))
    config = SplitConfig(
        train=float(split.get("train", 0.90)),
        validation=float(split.get("validation", 0.05)),
        test=float(split.get("test", 0.05)),
        seed=seed,
        max_samples_per_shard=max_samples_per_shard,
    )
    return config, data


def _source_of(root: Path, path: Path) -> str:
    """PGN 的 source 取相对棋谱根目录的第一层目录名。"""
    relative = path.relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else "其他"


def _parse_records(root: Path) -> tuple[list, list[tuple[str, str]]]:
    """扫描全部 CBL 并逐个解析 PGN；单文件失败只收集不中断。"""
    records, failures = scan_cbl_directory(root)
    collected: list = list(records)
    failure_list: list[tuple[str, str]] = list(failures)
    pgn_paths = sorted(
        root.glob("**/*.pgn"), key=lambda item: item.relative_to(root).as_posix()
    )
    for path in pgn_paths:
        relative = path.relative_to(root).as_posix()
        try:
            collected.extend(parse_pgn_file(path, root=root, source=_source_of(root, path)))
        except (PgnParseError, OSError, ValueError) as exc:
            failure_list.append((relative, f"{type(exc).__name__}: {exc}"))
    return collected, failure_list


def _print_stats(
    records: list,
    failures: list[tuple[str, str]],
    valid: list,
    rejected: list[tuple[object, object]],
    manifest: dict,
    output_dir: Path,
) -> None:
    print(f"解析成功 {len(records)} 局；失败文件 {len(failures)} 个")
    for path, reason in failures:
        print(f"  失败 {path}: {reason}")
    print(f"回放校验通过 {len(valid)} 局；隔离 {len(rejected)} 局")
    if rejected:
        reasons = Counter(result.reason for _, result in rejected)
        summary = ", ".join(f"{reason}={count}" for reason, count in sorted(reasons.items()))
        print(f"  隔离原因：{summary}")
    dedupe = manifest.get("dedupe")
    if isinstance(dedupe, dict):
        print(
            f"去重：输入 {dedupe['input_records']} 局，唯一 {dedupe['unique_games']} 局，"
            f"移除 {dedupe['removed_records']} 局"
        )
        duplicate_sources = dedupe.get("duplicate_sources") or {}
        if duplicate_sources:
            print(
                "  重复来源："
                + "，".join(f"{source}={count}" for source, count in duplicate_sources.items())
            )
    print(
        f"样本 {manifest['sample_count']} 个："
        + "，".join(
            f"{split}={manifest['splits'][split]['samples']}"
            for split in ("train", "validation", "test")
        )
    )
    shard_count = sum(len(manifest["splits"][split]["shards"]) for split in manifest["splits"])
    print(f"分片 {shard_count} 个；manifest: {output_dir / 'manifest.json'}")


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口；成功返回 0，任何不可继续错误返回 1。"""
    args = _build_parser().parse_args(argv)
    try:
        input_root = args.input.resolve()
        output_dir = args.output.resolve()
        config, data = _load_split_config(
            args.config.resolve(),
            seed_override=args.seed,
            max_samples_per_shard=args.max_samples_per_shard,
        )
        if not input_root.is_dir():
            raise FileNotFoundError(f"棋谱输入目录不存在：{input_root}")

        value_loss = data.get("value_loss_weight")
        print(f"配置：seed={config.seed}，value_loss_weight={value_loss}（仅记录）")

        codec = ActionCodec()
        feature_codec = FeatureCodec()
        records, failures = _parse_records(input_root)
        valid, rejected = filter_valid_records(records)
        unique_records, dedupe_stats = dedupe_records(valid)
        manifest = build_dataset(
            unique_records,
            output_dir,
            codec=codec,
            feature_codec=feature_codec,
            config=config,
            parse_failures=failures,
            dedupe_stats=dedupe_stats,
        )
        _print_stats(records, failures, valid, rejected, manifest, output_dir)
        return 0
    except Exception as exc:  # CLI 边界：打印原因并返回非零退出码
        print(f"数据集构建失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
