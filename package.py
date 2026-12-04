"""把 checkpoint、ONNX 模型与动作表打包成一个可直接交给 GUI 的目录。

用法（在楚小将项目根目录执行）：
    uv run python package.py
    uv run python package.py --checkpoint checkpoints/current/current.pt
    uv run python package.py --output-dir target

输出目录默认是项目根下的 target/，内容：
    model.onnx       完整 policy/value 模型
    model_value.onnx 只输出 value 的模型（可选）
    actions.bin      2086 动作表
    manifest.json    文件清单、哈希与训练/导出元数据
    README.txt       给 GUI 使用者的说明

GUI 设置中的“模型”页只需指定这个目录；目录移动后重新指定即可。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from export_onnx import export_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="打包楚小将 ONNX 推理资产")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="checkpoint 路径；默认优先 beta，其次 current",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "target",
        help="输出目录，默认 target/",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset，默认 17")
    parser.add_argument(
        "--no-value",
        action="store_true",
        help="不导出 value-only 模型",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="导出前删除输出目录（危险；只建议用于 target/）",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def default_checkpoint() -> Path:
    beta = ROOT / "checkpoints" / "beta" / "楚小将-beta.pt"
    if beta.is_file():
        return beta
    return ROOT / "checkpoints" / "current" / "current.pt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path: Path, role: str) -> dict[str, object]:
    return {
        "role": role,
        "name": path.name,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> None:
    args = parse_args()
    checkpoint = resolve(args.checkpoint) if args.checkpoint else default_checkpoint()
    if not checkpoint.is_file():
        raise SystemExit(f"缺少 checkpoint: {checkpoint}")
    if args.opset <= 0:
        raise SystemExit(f"opset 必须为正: {args.opset}")

    output_dir = resolve(args.output_dir)
    if args.clean and output_dir.exists():
        if output_dir.resolve() == ROOT.resolve():
            raise SystemExit("拒绝清空项目根目录")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "model.onnx"
    actions_path = output_dir / "actions.bin"
    metadata = export_checkpoint(
        checkpoint,
        model_path,
        opset=args.opset,
        value_only=not args.no_value,
        actions_bin=actions_path,
    )

    # export_checkpoint 还会写 model.json；把它并入 manifest 后删除，保持目录简洁。
    temporary_metadata = model_path.with_suffix(".json")
    if temporary_metadata.is_file():
        temporary_metadata.unlink()

    files: list[dict[str, object]] = [
        file_entry(model_path, "policy_value"),
        file_entry(actions_path, "actions"),
    ]
    value_model: Path | None = None
    if not args.no_value:
        value_model = model_path.with_name("model_value.onnx")
        if not value_model.is_file():
            raise SystemExit(f"value-only 模型未生成: {value_model}")
        files.append(file_entry(value_model, "value"))

    manifest: dict[str, object] = {
        "format": "chuxiaojiang-package-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": sha256_file(checkpoint),
        "feature_version": metadata.get("feature_version"),
        "action_map_hash": metadata.get("action_map_hash"),
        "model_config": metadata.get("model_config"),
        "input_shape": metadata.get("input_shape"),
        "outputs": metadata.get("outputs"),
        "opset": metadata.get("opset"),
        "files": files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    readme = output_dir / "README.txt"
    readme.write_text(
        "楚小将 ONNX 推理包\n"
        "\n"
        "GUI 设置 → 模型 → 模型目录：选择本目录。\n"
        "运行程序需要 onnxruntime.dll 与 chineseChess.exe 同目录（构建时已复制）。\n"
        "\n"
        f"全量模型: {model_path.name}\n"
        f"值模型:   {value_model.name if value_model else '(未导出)'}\n"
        f"动作表:   {actions_path.name}\n"
        f"元数据:   {manifest_path.name}\n"
        "\n"
        "移动本目录后，在 GUI 设置中重新选择即可。\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"输出目录: {output_dir}")
    print(f"全量模型: {model_path}")
    if value_model:
        print(f"值模型: {value_model}")
    print(f"动作表: {actions_path}")
    print(f"清单: {manifest_path}")


if __name__ == "__main__":
    main()
