"""YAML 配置加载：顶层段整段替换，代码内禁止硬编码超参。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = (
    "default.yaml",
    "model.yaml",
    "training.yaml",
    "search.yaml",
    "selfplay.yaml",
)


def load_config(config_dir: Path | None = None) -> dict[str, Any]:
    """按 default → model → training → search → selfplay 顺序加载，后加载文件顶层键整段替换前值。

    Raises:
        FileNotFoundError: 任一配置文件缺失。
        ValueError: 文件顶层不是映射，或缺少必需配置段。
    """
    directory = Path(config_dir) if config_dir is not None else (
        Path(__file__).resolve().parents[3] / "configs"
    )
    merged: dict[str, Any] = {}
    for name in CONFIG_FILES:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"配置文件不存在: {path}")
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"配置文件顶层必须为映射: {path}")
        merged.update(payload)
    for section in ("model", "training", "data"):
        if section not in merged:
            raise ValueError(f"配置缺少 {section} 段")
    return merged
