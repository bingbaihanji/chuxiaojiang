"""持久化登记不可变自对弈数据集，并选择近期历史 run 用于再训练。"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

POOL_FORMAT = "chuxiaojiang-selfplay-pool-v1"
POOL_FILE = "pool.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PoolEntry:
    """一个已完成且不允许再写入的自对弈数据集。"""

    dataset_dir: str
    manifest_sha256: str
    sample_count: int
    record_count: int
    model_sha256: str
    search_config_version: str
    registered_at: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "dataset_dir": self.dataset_dir,
            "manifest_sha256": self.manifest_sha256,
            "sample_count": self.sample_count,
            "record_count": self.record_count,
            "model_sha256": self.model_sha256,
            "search_config_version": self.search_config_version,
            "registered_at": self.registered_at,
        }

    @classmethod
    def from_mapping(cls, payload: object) -> PoolEntry:
        if not isinstance(payload, dict):
            raise ValueError("数据池条目必须是对象")
        required = (
            "dataset_dir",
            "manifest_sha256",
            "sample_count",
            "record_count",
            "model_sha256",
            "search_config_version",
            "registered_at",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"数据池条目缺少字段: {missing}")
        return cls(
            dataset_dir=str(payload["dataset_dir"]),
            manifest_sha256=str(payload["manifest_sha256"]),
            sample_count=int(payload["sample_count"]),
            record_count=int(payload["record_count"]),
            model_sha256=str(payload["model_sha256"]),
            search_config_version=str(payload["search_config_version"]),
            registered_at=str(payload["registered_at"]),
        )


class SelfPlayDatasetPool:
    """仅维护索引，不删除或修改已完成的自对弈 run。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / POOL_FILE

    def register(self, dataset_dir: Path) -> PoolEntry:
        """校验 manifest 后登记 run；同一目录重复登记不会产生重复条目。"""
        directory = Path(dataset_dir).resolve()
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"缺少自对弈 manifest: {manifest_path}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("kind") != "selfplay":
            raise ValueError(f"不是自对弈数据集: {manifest_path}")
        if int(payload.get("sample_count", 0)) <= 0:
            raise ValueError(f"自对弈数据集没有样本: {manifest_path}")
        try:
            dataset_text = directory.relative_to(self.root).as_posix()
        except ValueError:
            dataset_text = str(directory)
        entry = PoolEntry(
            dataset_dir=dataset_text,
            manifest_sha256=_sha256_file(manifest_path),
            sample_count=int(payload["sample_count"]),
            record_count=int(payload.get("record_count", 0)),
            model_sha256=str(payload.get("model_sha256", "")),
            search_config_version=str(payload.get("search_config_version", "")),
            registered_at=datetime.now(UTC).isoformat(),
        )
        entries = [item for item in self.entries() if self._resolve(item) != directory]
        entries.append(entry)
        self._write(entries)
        return entry

    def entries(self) -> list[PoolEntry]:
        """返回登记顺序的条目，并拒绝格式不完整的索引。"""
        if not self.path.is_file():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("format") != POOL_FORMAT:
            raise ValueError(f"数据池索引格式非法: {self.path}")
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError(f"数据池索引 entries 非列表: {self.path}")
        return [PoolEntry.from_mapping(item) for item in raw_entries]

    def recent(
        self,
        limit: int,
        *,
        exclude: Iterable[Path] = (),
    ) -> list[Path]:
        """返回最近的有效 run；失效路径会被跳过而不是静默用于训练。"""
        if limit < 0:
            raise ValueError(f"history run 数不能为负: {limit}")
        excluded = {Path(path).resolve() for path in exclude}
        selected: list[Path] = []
        for entry in reversed(self.entries()):
            directory = self._resolve(entry)
            if directory in excluded:
                continue
            manifest = directory / "manifest.json"
            if not manifest.is_file():
                continue
            if _sha256_file(manifest) != entry.manifest_sha256:
                raise ValueError(f"自对弈 manifest 已变更，拒绝混入训练: {manifest}")
            selected.append(directory)
            if len(selected) >= limit:
                break
        selected.reverse()
        return selected

    def _resolve(self, entry: PoolEntry) -> Path:
        path = Path(entry.dataset_dir)
        return (self.root / path).resolve() if not path.is_absolute() else path.resolve()

    def _write(self, entries: list[PoolEntry]) -> None:
        payload = {
            "format": POOL_FORMAT,
            "entries": [entry.to_mapping() for entry in entries],
        }
        temporary = self.path.with_suffix(".json.tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink()
