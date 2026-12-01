"""Train a GestureOS model outside the app.

Examples:
    python scripts/train_model.py --dataset "%APPDATA%/GestureOS/training/samples.jsonl" --out my_model.gmodel
    python scripts/train_model.py --kind knn
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gestureos.recognition.custom_model import default_model_path
from gestureos.training.dataset import default_dataset_path
from gestureos.training.trainer import train_from_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在本机训练 GestureOS 自定义模型")
    parser.add_argument("--dataset", default=str(default_dataset_path()), help="样本 JSONL 路径")
    parser.add_argument("--out", default="", help="输出 .gmodel 路径")
    parser.add_argument("--kind", choices=["auto", "mlp", "knn"], default="auto")
    parser.add_argument("--name", default="", help="模型名称")
    args = parser.parse_args(argv)

    name = args.name or f"自定义模型_{datetime.now():%Y%m%d_%H%M%S}"
    try:
        result = train_from_dataset(args.dataset, kind=args.kind, name=name)
    except Exception as exc:
        print(f"训练失败：{exc}", file=sys.stderr)
        return 1

    try:
        target = args.out or str(default_model_path().with_name(f"{name}.gmodel"))
    except ValueError:
        print("模型名称不合法（不能包含路径分隔符）", file=sys.stderr)
        return 1
    try:
        result.model.save(target)
    except OSError as exc:
        print(f"保存失败：{exc}", file=sys.stderr)
        return 1
    print(f"模型已保存：{target}")
    print(f"类型：{result.model.kind} · 验证准确率：{result.accuracy * 100:.1f}%")
    print(f"训练 / 验证样本：{result.train_samples} / {result.val_samples} · 耗时 {result.seconds:.1f}s")
    for label, value in sorted(result.per_class.items()):
        print(f"  {label:<12} {value * 100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
