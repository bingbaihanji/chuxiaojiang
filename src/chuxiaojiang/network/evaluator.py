"""统一评估接口：搜索层只依赖本 Protocol，不感知 PyTorch / ONNX 细节。"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Evaluator(Protocol):
    """局面评估器接口。

    实现方可替换为 TorchEvaluator / ONNXEvaluator / HandCraftedEvaluator /
    RandomEvaluator / MockEvaluator。视角约定见 docs/04-开发约定.md。
    """

    def evaluate(
        self,
        features: NDArray[np.floating],
        legal_actions: list[int],
    ) -> tuple[NDArray[np.floating], float]:
        """评估当前局面。

        Args:
            features: 形状 (C, 10, 9) 的局面特征张量（FeatureCodec 输出）。
            legal_actions: 合法动作 ID 列表（ActionCodec 编码）。

        Returns:
            (policy, value)：policy 为与 legal_actions 对齐的概率或排序分；
            value 为当前走子方视角的胜负预测，取值 [-1, 1]。
        """
        ...
