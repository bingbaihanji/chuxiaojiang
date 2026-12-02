"""IDEA 用续训启动器：从 latest checkpoint 续训到 10 epoch。"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name, value in (
    ("PYTHONUTF8", "1"),
    ("CUDA_CACHE_PATH", str(ROOT / ".cuda-cache")),
    ("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".torch-cache" / "inductor")),
    ("TORCH_EXTENSIONS_DIR", str(ROOT / ".torch-cache" / "extensions")),
):
    os.environ.setdefault(name, value)

TRAIN_SCRIPT = ROOT / "scripts" / "train_supervised.py"
LATEST_CHECKPOINT = ROOT / "checkpoints" / "latest" / "latest.pt"


def main() -> None:
    if not LATEST_CHECKPOINT.is_file():
        raise SystemExit(f"缺少最新 checkpoint: {LATEST_CHECKPOINT}")
    sys.argv = [
        str(TRAIN_SCRIPT),
        "--epochs",
        "10",
        "--resume",
        str(LATEST_CHECKPOINT),
    ]
    runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
