"""best/latest/training 三目录模型版本管理。"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chuxiaojiang.training.checkpoint import save_checkpoint

METRIC_FILE = "metric.json"


class ModelRegistry:
    """training/ 按 epoch 唯一归档；latest/ 原子更新；best/ 仅在指标提升时替换。"""

    def __init__(
        self,
        root: Path,
        *,
        best_metric: str = "val_top1",
        best_mode: str = "max",
    ) -> None:
        if best_mode not in ("max", "min"):
            raise ValueError(f"best_mode 必须为 'max' 或 'min': {best_mode!r}")
        self.root = Path(root)
        self.training_dir = self.root / "training"
        self.latest_dir = self.root / "latest"
        self.best_dir = self.root / "best"
        self.best_archive_dir = self.best_dir / "archive"
        for directory in (
            self.training_dir,
            self.latest_dir,
            self.best_dir,
            self.best_archive_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.best_metric = best_metric
        self.best_mode = best_mode

    def save_training(self, checkpoint: Mapping[str, Any], epoch: int) -> Path:
        """按 epoch 唯一保存；同 epoch 重复写入视为错误。"""
        path = self.training_dir / f"epoch_{int(epoch):04d}.pt"
        if path.exists():
            raise FileExistsError(f"训练归档已存在，拒绝覆盖: {path}")
        save_checkpoint(path, checkpoint)
        return path

    def save_latest(self, checkpoint: Mapping[str, Any]) -> Path:
        """原子替换 latest.pt；历史训练快照由 training/ 保留。"""
        path = self.latest_dir / "latest.pt"
        save_checkpoint(path, checkpoint)
        return path

    def best_metrics(self) -> dict[str, Any] | None:
        """返回 best/metric.json；文件不存在返回 None。"""
        path = self.best_dir / METRIC_FILE
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "value" not in payload:
            raise ValueError(f"best 指标文件格式非法: {path}")
        return payload

    def save_best(self, checkpoint: Mapping[str, Any], metrics: Mapping[str, float]) -> bool:
        """指标提升时替换 best.pt；旧 best 先归档，返回是否晋级。"""
        if self.best_metric not in metrics:
            raise ValueError(f"指标缺 {self.best_metric}: {sorted(metrics)}")
        value = float(metrics[self.best_metric])
        current = self.best_metrics()
        old_value = float(current["value"]) if current is not None else None
        improved = old_value is None or (
            value > old_value if self.best_mode == "max" else value < old_value
        )
        if not improved:
            return False

        best_path = self.best_dir / "best.pt"
        if best_path.exists():
            if current is None:
                raise ValueError("best.pt 存在但缺少 metric.json，拒绝覆盖")
            old_epoch = int(current.get("epoch", int(checkpoint["epoch"])))
            archive = self.best_archive_dir / f"epoch_{old_epoch:04d}.pt"
            if archive.exists():
                raise FileExistsError(f"best 归档已存在，拒绝覆盖: {archive}")
            shutil.copy2(best_path, archive)

        save_checkpoint(best_path, checkpoint)
        payload = {
            "metric": self.best_metric,
            "mode": self.best_mode,
            "value": value,
            "epoch": int(checkpoint["epoch"]),
            "global_step": int(checkpoint["global_step"]),
        }
        self._write_metric(payload)
        return True

    def _write_metric(self, payload: Mapping[str, Any]) -> None:
        path = self.best_dir / METRIC_FILE
        temporary = path.with_name(path.name + ".tmp")
        text = json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        try:
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
