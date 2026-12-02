"""ONNX 评估器：把导出模型接入统一 Evaluator 协议。

ONNX Runtime 与 PyTorch 都是可选推理后端；本模块延迟导入，避免未安装
ONNX 依赖时影响训练与搜索。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from chuxiaojiang.codec.feature_codec import (
    BOARD_H,
    BOARD_W,
    FEATURE_VERSION,
    NUM_CHANNELS,
)


class ONNXEvaluator:
    """基于 ONNX Runtime 的 PolicyValue 评估器；输入输出与 TorchEvaluator 对齐。"""

    def __init__(
        self,
        model_path: Path,
        *,
        metadata_path: Path | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - 依赖缺失属于环境错误
            raise ImportError(
                "ONNXEvaluator 需要 onnxruntime，请先安装: "
                "uv pip install onnx onnxruntime"
            ) from exc

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX 模型不存在: {model_path}")
        metadata_file = (
            Path(metadata_path)
            if metadata_path is not None
            else model_path.with_suffix(".json")
        )
        if not metadata_file.is_file():
            raise FileNotFoundError(f"ONNX 元数据不存在: {metadata_file}")
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if int(metadata["feature_version"]) != FEATURE_VERSION:
            raise ValueError(
                f"ONNX feature_version={metadata['feature_version']}，"
                f"当前特征版本 {FEATURE_VERSION}"
            )

        self._session = ort.InferenceSession(
            str(model_path),
            providers=list(providers or ["CPUExecutionProvider"]),
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [item.name for item in self._session.get_outputs()]
        if len(self._output_names) < 2:
            raise ValueError(
                f"ONNX 模型应输出 policy_logits 与 value，实际输出 {self._output_names}"
            )
        self.feature_version = FEATURE_VERSION
        self.action_map_hash = str(metadata["action_map_hash"])
        self.model_config = dict(metadata.get("model_config", {}))
        self._channels = NUM_CHANNELS
        self._board_h = BOARD_H
        self._board_w = BOARD_W

    def evaluate(
        self,
        features: NDArray[np.float32],
        legal_actions: list[int],
    ) -> tuple[NDArray[np.float32], float]:
        """返回合法动作概率分布与当前走子方 value。"""
        array = np.asarray(features, dtype=np.float32)
        expected = (self._channels, self._board_h, self._board_w)
        if array.shape != expected:
            raise ValueError(f"特征形状应为 {expected}，实际为 {array.shape}")
        if not legal_actions:
            raise ValueError("legal_actions 不能为空")

        outputs = self._session.run(
            self._output_names,
            {self._input_name: array[np.newaxis, ...]},
        )
        logits = np.asarray(outputs[0])
        value = float(np.asarray(outputs[1]).reshape(-1)[0])
        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError(f"ONNX policy_logits 形状非法: {logits.shape}")
        legal = np.asarray(legal_actions, dtype=np.int64)
        selected = logits[0].astype(np.float64)[legal]
        selected -= selected.max()
        weights = np.exp(selected)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("ONNX policy 输出无法归一化")
        return (weights / total).astype(np.float32), value

    def evaluate_value(self, features: NDArray[np.float32]) -> float:
        """返回当前走子方视角 value；ONNX 图仍会计算 policy 头。"""
        array = np.asarray(features, dtype=np.float32)
        expected = (self._channels, self._board_h, self._board_w)
        if array.shape != expected:
            raise ValueError(f"特征形状应为 {expected}，实际为 {array.shape}")
        outputs = self._session.run(
            self._output_names,
            {self._input_name: array[np.newaxis, ...]},
        )
        if len(outputs) < 2:
            raise ValueError("ONNX 模型缺少 value 输出")
        return float(np.asarray(outputs[1]).reshape(-1)[0])
