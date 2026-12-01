"""Print the feature diagnostics collected while recording training samples.

Usage:
    python scripts/diagnose.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gestureos.training.diagnostics import default_diagnostics_path, summarize


def main() -> int:
    path = default_diagnostics_path()
    print(f"诊断文件：{path}")
    print()
    for line in summarize():
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
