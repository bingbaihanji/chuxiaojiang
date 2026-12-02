"""数据集可复现性终验：两次构建比对、划分无泄漏、字段范围与 manifest 一致性。"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from chuxiaojiang.codec.feature_codec import FEATURE_VERSION, NUM_CHANNELS
from chuxiaojiang.data.dataset import (
    SPLITS,
    SplitConfig,
    action_map_sha256,
    split_for_game,
    split_thresholds,
)
from chuxiaojiang.notation.iccs import BOARD_FILES, BOARD_RANKS

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "chessmanual"
CONFIG = ROOT / "configs" / "default.yaml"
TEMP_A = ROOT / "datasets" / "_verify_a"
TEMP_B = ROOT / "datasets" / "_verify_b"
SHARD_FIELDS = {
    "features",
    "action_ids",
    "values",
    "value_valid",
    "halfmove",
    "in_check",
    "tiers",
    "game_ids",
    "plies",
}
MAX_SAMPLES_PER_SHARD = 50000

_FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    """记录单项校验结果，失败时保留标签与诊断信息用于最终汇总。"""
    if condition:
        print(f"PASS  {label}")
    else:
        _FAILURES.append(label)
        print(f"FAIL  {label}" + (f"：{detail}" if detail else ""))


def _cleanup() -> None:
    for path in (TEMP_A, TEMP_B):
        shutil.rmtree(path, ignore_errors=True)


def _sha256_file(path: Path, extra: Any | None = None) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
            if extra is not None:
                extra.update(chunk)
    return hasher.hexdigest()


def _run_build(output_dir: Path, seed: int) -> int:
    """以独立子进程运行 CLI，避免两次构建在同一进程内叠加内存峰值。"""
    print(f"--- 构建 {output_dir} ---")
    command = [
        sys.executable,
        "-m",
        "chuxiaojiang.cli.convert_data",
        "--input",
        str(INPUT),
        "--output",
        str(output_dir),
        "--config",
        str(CONFIG),
        "--seed",
        str(seed),
        "--max-samples-per-shard",
        str(MAX_SAMPLES_PER_SHARD),
    ]
    try:
        completed = subprocess.run(command, cwd=ROOT, check=False)
    except OSError as exc:
        print(f"FAIL  无法启动构建子进程：{exc}")
        return 1
    return completed.returncode


def _load_manifest(output_dir: Path) -> dict:
    path = output_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"manifest 不存在：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_shard(
    path: Path, expected_sha: str, expected_samples: int, extra: Any | None = None
) -> set[str]:
    """校验单个分片的字段、dtype、取值域，返回其覆盖的 game_id 集合。"""
    check(f"分片存在 {path.name}", path.is_file(), str(path))
    if not path.is_file():
        return set()
    actual_sha = _sha256_file(path, extra)
    check(
        f"分片 SHA 匹配 {path.name}",
        actual_sha == expected_sha,
        f"manifest={expected_sha} actual={actual_sha}",
    )

    with np.load(path, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    check(
        f"分片字段齐全 {path.name}",
        set(arrays) == SHARD_FIELDS,
        f"实际字段={sorted(arrays)}",
    )

    features = arrays.get("features")
    action_ids = arrays.get("action_ids")
    values = arrays.get("values")
    value_valid = arrays.get("value_valid")
    halfmove = arrays.get("halfmove")
    in_check = arrays.get("in_check")
    tiers = arrays.get("tiers")
    game_ids = arrays.get("game_ids")
    plies = arrays.get("plies")
    if any(
        item is None
        for item in (
            features,
            action_ids,
            values,
            value_valid,
            halfmove,
            in_check,
            tiers,
            game_ids,
            plies,
        )
    ):
        check(f"分片字段可读取 {path.name}", False)
        return set()

    count = int(features.shape[0])
    check(
        f"分片样本数 {path.name}",
        count == int(expected_samples),
        f"manifest={expected_samples} actual={count}",
    )
    feature_shape_ok = (
        features.ndim == 4
        and features.shape[1:] == (NUM_CHANNELS, BOARD_RANKS, BOARD_FILES)
    )
    check(f"features shape {path.name}", feature_shape_ok, str(features.shape))
    check(f"features dtype {path.name}", features.dtype == np.uint8, str(features.dtype))
    if feature_shape_ok:
        check(
            f"features 通道 15/16 为 0 {path.name}",
            not np.any(features[:, 15, :, :]) and not np.any(features[:, 16, :, :]),
            f"15={int(np.count_nonzero(features[:, 15]))}"
            f" 16={int(np.count_nonzero(features[:, 16]))}",
        )
    check(f"action_ids dtype {path.name}", action_ids.dtype == np.int32, str(action_ids.dtype))
    action_range = (
        f"min={int(action_ids.min()) if count else '-'} "
        f"max={int(action_ids.max()) if count else '-'}"
    )
    check(
        f"action_ids 范围 {path.name}",
        action_ids.shape == (count,)
        and (count == 0 or (int(action_ids.min()) >= 0 and int(action_ids.max()) < 2086)),
        action_range,
    )
    check(f"values dtype {path.name}", values.dtype == np.float32, str(values.dtype))
    check(
        f"values 范围 {path.name}",
        values.shape == (count,)
        and bool(np.all(np.isfinite(values)))
        and (count == 0 or (float(values.min()) >= -1.0 and float(values.max()) <= 1.0)),
        f"min={float(values.min()) if count else '-'} max={float(values.max()) if count else '-'}",
    )
    check(
        f"value_valid dtype/取值 {path.name}",
        value_valid.dtype == np.uint8
        and value_valid.shape == (count,)
        and bool(np.all(np.isin(value_valid, (0, 1)))),
    )
    if count >= 2:
        # 样本按“原始、镜像”成对排列；镜像样本当前走子方为原对手，value 必须取反。
        original_values = values[0 : count - 1 : 2]
        mirrored_values = values[1:count:2]
        pair_valid = value_valid[0 : count - 1 : 2] & value_valid[1:count:2]
        expected = np.where(pair_valid.astype(bool), -original_values, original_values)
        check(
            f"镜像样本 value 取反 {path.name}",
            bool(np.allclose(mirrored_values, expected, atol=1e-6)),
            f"mismatch={int(np.count_nonzero(~np.isclose(mirrored_values, expected, atol=1e-6)))}",
        )
    check(f"halfmove dtype {path.name}", halfmove.dtype == np.uint8, str(halfmove.dtype))
    check(
        f"halfmove 范围 {path.name}",
        halfmove.shape == (count,)
        and (count == 0 or int(halfmove.max()) <= 120),
    )
    check(
        f"in_check dtype/取值 {path.name}",
        in_check.dtype == np.uint8
        and in_check.shape == (count,)
        and bool(np.all(np.isin(in_check, (0, 1)))),
    )
    check(
        f"tiers dtype/取值 {path.name}",
        tiers.dtype == np.uint8
        and tiers.shape == (count,)
        and bool(np.all(np.isin(tiers, (0, 1)))),
    )
    check(f"plies dtype {path.name}", plies.dtype == np.int32, str(plies.dtype))
    check(
        f"plies 范围 {path.name}",
        plies.shape == (count,) and (count == 0 or int(plies.min()) >= 0),
    )
    check(
        f"game_ids 长度/类型 {path.name}",
        game_ids.shape == (count,) and game_ids.dtype.kind in ("U", "S"),
        f"shape={game_ids.shape} dtype={game_ids.dtype}",
    )
    return {str(value) for value in game_ids}


def _validate_split(output_dir: Path, manifest: dict, split: str) -> set[str]:
    entry = manifest["splits"][split]
    total = 0
    game_ids: set[str] = set()
    aggregate = hashlib.sha256()
    for shard in entry["shards"]:
        game_ids.update(
            _validate_shard(
                output_dir / shard["path"],
                shard["sha256"],
                int(shard["samples"]),
                aggregate,
            )
        )
        total += int(shard["samples"])
    check(
        f"{split} 样本数与分片合计一致",
        total == int(entry["samples"]),
        f"manifest={entry['samples']} shards={total}",
    )
    check(
        f"{split} split 聚合 SHA 匹配",
        aggregate.hexdigest() == entry.get("sha256"),
        f"manifest={entry.get('sha256')} actual={aggregate.hexdigest()}",
    )
    return game_ids


def main() -> int:
    _cleanup()
    try:
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        expected_action_sha = config["action"]["dictionary_sha256"]
        seed = int(config.get("project", {}).get("seed", 42))

        code_a = _run_build(TEMP_A, seed)
        code_b = _run_build(TEMP_B, seed)
        check("构建 A 退出码为 0", code_a == 0, str(code_a))
        check("构建 B 退出码为 0", code_b == 0, str(code_b))
        if code_a != 0 or code_b != 0:
            print("数据集构建失败，跳过后续校验")
            return 1

        manifest_a = _load_manifest(TEMP_A)
        manifest_b = _load_manifest(TEMP_B)

        # 1. 可复现性：两次构建的 manifest 与分片字节哈希完全一致。
        check("两次构建 manifest 完全一致", manifest_a == manifest_b)
        check(
            "两次构建样本数一致",
            manifest_a["sample_count"] == manifest_b["sample_count"],
            f"{manifest_a.get('sample_count')} vs {manifest_b.get('sample_count')}",
        )
        for split in SPLITS:
            entry_a = manifest_a["splits"][split]
            entry_b = manifest_b["splits"][split]
            check(
                f"{split} 分片 SHA 与样本数一致",
                entry_a["shards"] == entry_b["shards"]
                and entry_a["samples"] == entry_b["samples"],
            )

        # 2. manifest 基本字段与动作字典口径。
        check("manifest version=1", manifest_a.get("version") == 1)
        check("manifest feature_version 正确", manifest_a.get("feature_version") == FEATURE_VERSION)
        check(
            "分片容量为偶数（镜像对不跨分片）",
            MAX_SAMPLES_PER_SHARD % 2 == 0,
            str(MAX_SAMPLES_PER_SHARD),
        )
        check(
            "manifest augmentation 正确",
            manifest_a.get("augmentation") == "rotate180_swap_color",
            str(manifest_a.get("augmentation")),
        )
        check("manifest seed 正确", manifest_a.get("seed") == seed)
        check(
            "manifest action SHA 与配置一致",
            manifest_a.get("action_map_sha256") == expected_action_sha,
            f"manifest={manifest_a.get('action_map_sha256')} config={expected_action_sha}",
        )
        check(
            "动作字典实算 SHA 与配置一致",
            action_map_sha256() == expected_action_sha,
            action_map_sha256(),
        )

        split_samples = sum(int(manifest_a["splits"][split]["samples"]) for split in SPLITS)
        check(
            "manifest 总样本数与 split 合计一致",
            int(manifest_a["sample_count"]) == split_samples,
            f"{manifest_a['sample_count']} vs {split_samples}",
        )

        # 2.1 去重统计与 manifest 记录数一致（去重必须在划分之前完成）。
        dedupe = manifest_a.get("dedupe")
        check("manifest 含去重统计", isinstance(dedupe, dict))
        if isinstance(dedupe, dict):
            check(
                "去重输入数 = 唯一数 + 移除数",
                int(dedupe["input_records"])
                == int(dedupe["unique_games"]) + int(dedupe["removed_records"]),
                str(dedupe),
            )
            check(
                "manifest record_count 等于去重后唯一数",
                int(manifest_a["record_count"]) == int(dedupe["unique_games"]),
                f"{manifest_a['record_count']} vs {dedupe['unique_games']}",
            )
            check(
                "重复来源计数合计等于移除数",
                sum(int(value) for value in dedupe["duplicate_sources"].values())
                == int(dedupe["removed_records"]),
                f"sources={dedupe['duplicate_sources']} removed={dedupe['removed_records']}",
            )

        # 2.2 split 阈值由配置比例计算：默认 90/5/5，且非默认比例同样生效。
        fractions = manifest_a["split"]
        expected_cuts = (
            round(float(fractions["train"]) * 100),
            round((float(fractions["train"]) + float(fractions["validation"])) * 100),
        )
        check(
            "manifest split_thresholds 与比例一致",
            manifest_a.get("split_thresholds")
            == {"train_cut": expected_cuts[0], "validation_cut": expected_cuts[1]},
            str(manifest_a.get("split_thresholds")),
        )
        check("默认配置切点为 90/95", expected_cuts == (90, 95), str(expected_cuts))
        default_config = SplitConfig(
            train=float(fractions["train"]),
            validation=float(fractions["validation"]),
            test=float(fractions["test"]),
            seed=seed,
        )
        check(
            "默认配置 split_thresholds=90/95",
            split_thresholds(default_config) == (90, 95),
            str(split_thresholds(default_config)),
        )
        ratio_config = SplitConfig(train=0.80, validation=0.10, test=0.10, seed=seed)
        ratio_ids = [f"{index:020d}" for index in range(10000)]
        ratio_counts = {
            split: sum(split_for_game(gid, seed, ratio_config) == split for gid in ratio_ids)
            for split in SPLITS
        }
        check(
            "非默认比例 0.8/0.1/0.1 生效",
            abs(ratio_counts["train"] - 8000) <= 200
            and abs(ratio_counts["validation"] - 1000) <= 200
            and abs(ratio_counts["test"] - 1000) <= 200,
            str(ratio_counts),
        )

        # 3. 分片字段校验与 game_id 收集（划分隔离要求按局不重叠）。
        split_ids = {
            split: _validate_split(TEMP_A, manifest_a, split) for split in SPLITS
        }
        unique_total = sum(len(ids) for ids in split_ids.values())
        check(
            "split 唯一 game_id 总数等于去重记录数",
            unique_total == int(manifest_a["record_count"]),
            f"{unique_total} vs {manifest_a['record_count']}",
        )
        if unique_total:
            for split in SPLITS:
                expected = float(fractions[split])
                actual = len(split_ids[split]) / unique_total
                check(
                    f"{split} game 比例符合配置",
                    abs(actual - expected) <= 0.03,
                    f"actual={actual:.4f} expected={expected:.4f}",
                )
        check(
            "train/validation game_id 不相交",
            not (split_ids["train"] & split_ids["validation"]),
            str(len(split_ids["train"] & split_ids["validation"])),
        )
        check(
            "train/test game_id 不相交",
            not (split_ids["train"] & split_ids["test"]),
            str(len(split_ids["train"] & split_ids["test"])),
        )
        check(
            "validation/test game_id 不相交",
            not (split_ids["validation"] & split_ids["test"]),
            str(len(split_ids["validation"] & split_ids["test"])),
        )
        print(
            f"split game 数：train={len(split_ids['train'])}，"
            f"validation={len(split_ids['validation'])}，test={len(split_ids['test'])}"
        )
    except Exception as exc:  # 验证脚本边界：汇总异常而非中断清理
        print(f"FAIL  验证异常：{type(exc).__name__}: {exc}")
        return 1
    finally:
        _cleanup()

    if _FAILURES:
        print(f"Dataset FAIL（{len(_FAILURES)} 项失败）")
        return 1
    print("Dataset PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
