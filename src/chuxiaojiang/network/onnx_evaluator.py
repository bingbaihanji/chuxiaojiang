"""ONNX Runtime implementation of the shared evaluator contract."""

from __future__ import annotations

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
from chuxiaojiang.network.model_package import load_model_metadata


class ONNXEvaluator:
    """Run a policy/value ONNX model and expose legal-move probabilities."""

    def __init__(
        self,
        model_path: Path,
        *,
        metadata_path: Path | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise ImportError("ONNXEvaluator requires onnxruntime") from exc

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model does not exist: {model_path}")
        metadata = load_model_metadata(model_path, metadata_path)
        if int(metadata["feature_version"]) != FEATURE_VERSION:
            raise ValueError(
                f"ONNX feature_version={metadata['feature_version']} "
                f"does not match runtime version {FEATURE_VERSION}"
            )

        self._session = ort.InferenceSession(
            str(model_path), providers=list(providers or ["CPUExecutionProvider"])
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [item.name for item in self._session.get_outputs()]
        if len(self._output_names) < 2:
            raise ValueError(
                f"ONNX model must expose policy_logits and value, got {self._output_names}"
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
        array = np.asarray(features, dtype=np.float32)
        expected = (self._channels, self._board_h, self._board_w)
        if array.shape != expected:
            raise ValueError(f"feature shape must be {expected}, got {array.shape}")
        if not legal_actions:
            raise ValueError("legal_actions must not be empty")
        outputs = self._session.run(
            self._output_names, {self._input_name: array[np.newaxis, ...]}
        )
        logits = np.asarray(outputs[0])
        value = float(np.asarray(outputs[1]).reshape(-1)[0])
        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError(f"invalid ONNX policy_logits shape: {logits.shape}")
        legal = np.asarray(legal_actions, dtype=np.int64)
        selected = logits[0].astype(np.float64)[legal]
        selected -= selected.max()
        weights = np.exp(selected)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("cannot normalize ONNX policy over legal actions")
        return (weights / total).astype(np.float32), value

    def evaluate_value(self, features: NDArray[np.float32]) -> float:
        array = np.asarray(features, dtype=np.float32)
        expected = (self._channels, self._board_h, self._board_w)
        if array.shape != expected:
            raise ValueError(f"feature shape must be {expected}, got {array.shape}")
        outputs = self._session.run(
            self._output_names, {self._input_name: array[np.newaxis, ...]}
        )
        if len(outputs) < 2:
            raise ValueError("ONNX model does not expose value")
        return float(np.asarray(outputs[1]).reshape(-1)[0])
