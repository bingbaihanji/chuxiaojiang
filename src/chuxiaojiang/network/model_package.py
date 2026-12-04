"""ONNX 模型包 manifest 的读取与完整性校验。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PACKAGE_FORMAT = "chuxiaojiang-package-v1"
ONNX_FORMAT = "chuxiaojiang-onnx-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_metadata(
    model_path: Path,
    metadata_path: Path | None = None,
) -> dict[str, Any]:
    """读取直出 ONNX sidecar 或发布包 manifest，并校验包内文件哈希。"""
    model = Path(model_path)
    candidate = Path(metadata_path) if metadata_path is not None else model.with_suffix(".json")
    if candidate.is_file():
        payload = _read_mapping(candidate)
        if payload.get("format") != ONNX_FORMAT:
            raise ValueError(f"ONNX 元数据格式非法: {candidate}")
        return dict(payload)

    manifest = model.parent / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"缺少 ONNX 元数据 {candidate} 或模型包 manifest {manifest}"
        )
    payload = _read_mapping(manifest)
    if payload.get("format") != PACKAGE_FORMAT:
        raise ValueError(f"模型包格式非法: {manifest}")
    _verify_package_files(model.parent, payload)
    required = ("feature_version", "action_map_hash", "model_config", "input_shape", "outputs")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"模型包 manifest 缺少字段 {missing}: {manifest}")
    return dict(payload)


def _read_mapping(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"元数据必须是对象: {path}")
    return payload


def _verify_package_files(directory: Path, manifest: Mapping[str, Any]) -> None:
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("模型包 manifest files 必须是非空列表")
    roles: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("模型包 files 条目必须是对象")
        name = entry.get("name")
        digest = entry.get("sha256")
        role = entry.get("role")
        if not isinstance(name, str) or not isinstance(digest, str) or not isinstance(role, str):
            raise ValueError("模型包 files 条目缺少 name/sha256/role")
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"模型包文件缺失: {path}")
        if sha256_file(path) != digest:
            raise ValueError(f"模型包文件 SHA-256 不匹配: {path}")
        roles.add(role)
    if "policy_value" not in roles or "actions" not in roles:
        raise ValueError("模型包必须包含 policy_value 模型和 actions 文件")
