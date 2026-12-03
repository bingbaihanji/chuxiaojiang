"""UCCI 引擎进程入口：加载模型、构造引擎并进入标准输入/输出会话。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from chuxiaojiang.network.evaluator import TorchEvaluator
from chuxiaojiang.network.onnx_evaluator import ONNXEvaluator
from chuxiaojiang.protocol.engine import ChessEngine
from chuxiaojiang.protocol.ucci import configure_console, run_stdio
from chuxiaojiang.search.opening_book import OpeningBook
from chuxiaojiang.search.search_config import SearchConfig
from chuxiaojiang.training.config import load_config

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "current" / "current.pt"
DEFAULT_ONNX = ROOT / "checkpoints" / "onnx" / "current.onnx"
DEFAULT_BOOK = ROOT / "assets" / "opening_book.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m chuxiaojiang.cli.engine",
        description="启动 UCCI 引擎进程（stdin/stdout 协议）",
    )
    parser.add_argument(
        "--backend", default="torch", choices=("torch", "onnx"), help="推理后端"
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="模型 checkpoint")
    parser.add_argument("--onnx-model", type=Path, default=None, help="ONNX 模型路径")
    parser.add_argument(
        "--device", default="cpu", choices=("cpu", "cuda"), help="推理设备"
    )
    parser.add_argument("--hash-mb", type=int, default=None, help="置换表容量（MB）")
    parser.add_argument("--time-ms", type=int, default=None, help="默认每步时限")
    parser.add_argument("--depth", type=int, default=None, help="默认搜索深度")
    parser.add_argument("--config-dir", type=Path, default=None, help="YAML 配置目录")
    parser.add_argument(
        "--book",
        type=Path,
        default=None,
        help="开局库 JSON；默认 assets/opening_book.json",
    )
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main(argv: list[str] | None = None) -> None:
    configure_console()
    args = parse_args(argv)
    if args.backend == "torch":
        checkpoint = _resolve(args.checkpoint or DEFAULT_CHECKPOINT)
        if not checkpoint.is_file():
            raise SystemExit(f"缺少 checkpoint: {checkpoint}")
        model_path = checkpoint
    else:
        model_path = _resolve(args.onnx_model or DEFAULT_ONNX)
        if not model_path.is_file():
            raise SystemExit(
                f"缺少 ONNX 模型: {model_path}；先运行 scripts/export_onnx.py"
            )
    if args.hash_mb is not None and args.hash_mb <= 0:
        raise SystemExit("--hash-mb 必须为正")
    if args.time_ms is not None and args.time_ms <= 0:
        raise SystemExit("--time-ms 必须为正")
    if args.depth is not None and args.depth <= 0:
        raise SystemExit("--depth 必须为正")
    book_path = _resolve(args.book) if args.book is not None else DEFAULT_BOOK
    if args.book is not None and not book_path.is_file():
        raise SystemExit(f"缺少开局库: {book_path}")

    config_dir = _resolve(args.config_dir) if args.config_dir is not None else ROOT / "configs"
    config = load_config(config_dir)
    search_config = SearchConfig.from_mapping(config["search"])
    overrides = {}
    if args.hash_mb is not None:
        overrides["transposition_table_mb"] = args.hash_mb
    if args.time_ms is not None:
        overrides["time_limit_ms"] = args.time_ms
    if args.depth is not None:
        overrides["max_depth"] = args.depth
    if overrides:
        search_config = replace(search_config, **overrides)

    try:
        if args.backend == "torch":
            evaluator = TorchEvaluator(model_path, device=args.device)
        else:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if args.device == "cuda"
                else ["CPUExecutionProvider"]
            )
            evaluator = ONNXEvaluator(model_path, providers=providers)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"模型加载失败: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    opening_book = OpeningBook(book_path) if book_path.is_file() else None
    engine = ChessEngine(
        evaluator,
        search_config=search_config,
        opening_book=opening_book,
    )
    run_stdio(engine)


if __name__ == "__main__":
    main()
