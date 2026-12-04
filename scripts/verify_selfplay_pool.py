"""验证自对弈数据池只登记不可变 manifest，并按时间选择历史 run。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from chuxiaojiang.selfplay.dataset_pool import SelfPlayDatasetPool

ROOT = Path(__file__).resolve().parents[1]


def _write_run(root: Path, name: str, samples: int) -> Path:
    directory = root / name
    directory.mkdir()
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "selfplay",
                "sample_count": samples,
                "record_count": samples // 2,
                "model_sha256": name,
                "search_config_version": "sha256:test",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return directory


def main() -> None:
    with tempfile.TemporaryDirectory(dir=ROOT / "logs") as temporary:
        root = Path(temporary) / "pool"
        root.mkdir()
        first = _write_run(root, "iteration_001", 20)
        second = _write_run(root, "iteration_002", 30)
        pool = SelfPlayDatasetPool(root)
        pool.register(first)
        pool.register(second)
        pool.register(second)
        assert len(pool.entries()) == 2
        assert pool.recent(1) == [second.resolve()]
        assert pool.recent(2, exclude=[second]) == [first.resolve()]
    print("SelfPlayDatasetPool PASS")


if __name__ == "__main__":
    main()
