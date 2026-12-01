"""Measure the four performance profiles on this machine.

Usage:
    python -m pip install psutil
    python scripts/benchmark.py --seconds 12

The numbers are per-process: CPU is normalised by the logical core count so it
matches what Task Manager shows. No hand needs to be in front of the camera;
the workload (capture + MediaPipe) is the same, only gesture classification is
skipped when no hand is visible.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil

from gestureos.app.engine import GestureEngine
from gestureos.config_store.store import load_config
from gestureos.performance import PROFILES


def measure(mode: str, seconds: float) -> dict[str, float | str]:
    config = load_config()
    config.settings.performance_mode = mode
    statuses = []
    engine = GestureEngine(config, statuses.append, lambda message: None)
    process = psutil.Process()
    process.cpu_percent(None)  # prime the counter
    memory: list[float] = []
    engine.start()
    time.sleep(3.0)  # warm up camera + landmarker before measuring
    engine._fps = 0.0
    engine._fps_window_start = time.perf_counter()
    engine._fps_count = 0
    engine._capture_count = 0
    statuses.clear()
    process.cpu_percent(None)
    memory.clear()
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        time.sleep(0.5)
        memory.append(process.memory_info().rss / (1024 * 1024))
    elapsed = time.perf_counter() - started
    engine.stop()

    cores = max(psutil.cpu_count(logical=True) or 1, 1)
    cpu = process.cpu_percent(None) / cores
    fps = [status.fps for status in statuses if status.fps > 0]
    latency = [status.latency_ms for status in statuses if status.latency_ms > 0]
    p95 = 0.0
    if latency:
        ordered = sorted(latency)
        p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return {
        "mode": mode,
        "label": PROFILES[mode].label,
        "capture": engine._capture_count / elapsed if elapsed > 0 else 0.0,
        "fps": statistics.median(fps) if fps else 0.0,
        "cpu": cpu,
        "mem": statistics.median(memory) if memory else 0.0,
        "inf_ms": statistics.median(latency) if latency else 0.0,
        "p95_ms": p95,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="测量 GestureOS 性能档位")
    parser.add_argument("--seconds", type=float, default=12.0, help="每档运行秒数")
    args = parser.parse_args()

    print(f"{'档位':<10} {'采集FPS':>8} {'推理FPS':>8} {'CPU%':>7} {'内存MB':>8} {'单帧ms':>8} {'P95ms':>8}")
    results = []
    for mode in ("full", "balanced", "performance", "eco"):
        result = measure(mode, max(5.0, args.seconds))
        results.append(result)
        print(
            f"{result['label']:<10} {result['capture']:>8.1f} {result['fps']:>8.1f} "
            f"{result['cpu']:>7.1f} {result['mem']:>8.0f} "
            f"{result['inf_ms']:>8.1f} {result['p95_ms']:>8.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
