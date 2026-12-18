"""Lightweight pipeline performance telemetry (stage timings, FPS, CPU/GPU)."""

from __future__ import annotations

import logging
import os
import resource
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


def _sample_cpu_memory() -> dict[str, Any]:
    info: dict[str, Any] = {"cpu_count": os.cpu_count() or 1}
    try:
        import psutil  # type: ignore[import-untyped]

        proc = psutil.Process()
        info["cpu_percent"] = round(float(psutil.cpu_percent(interval=None)), 1)
        info["ram_rss_mb"] = round(float(proc.memory_info().rss) / (1024 * 1024), 1)
        info["collector"] = "psutil"
    except (ImportError, OSError, RuntimeError):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        info["cpu_user_s"] = round(float(usage.ru_utime), 3)
        info["cpu_sys_s"] = round(float(usage.ru_stime), 3)
        # Linux ru_maxrss is in KiB
        info["max_rss_mb"] = round(float(usage.ru_maxrss) / 1024.0, 1)
        info["collector"] = "stdlib_resource"
    return info


def _sample_gpu() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            return {
                "available": True,
                "device_name": str(torch.cuda.get_device_name(dev_idx)),
                "memory_allocated_mb": round(float(torch.cuda.memory_allocated(dev_idx)) / (1024 * 1024), 1),
                "max_memory_allocated_mb": round(float(torch.cuda.max_memory_allocated(dev_idx)) / (1024 * 1024), 1),
            }
    except (ImportError, RuntimeError) as exc:
        logger.debug("GPU telemetry unavailable: %s", exc)
    return {"available": False}


@dataclass
class PipelineTelemetry:
    """Collects per-stage execution timings and resource snapshots for a single run."""

    stage_seconds: dict[str, float] = field(default_factory=dict)
    _start_wall: float = field(default_factory=time.perf_counter)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self.stage_seconds[name] = round(self.stage_seconds.get(name, 0.0) + elapsed, 4)

    def record_stage(self, name: str, elapsed_s: float) -> None:
        self.stage_seconds[name] = round(self.stage_seconds.get(name, 0.0) + max(0.0, elapsed_s), 4)

    def build_report(self, processed_frames: int, device: str = "cpu") -> dict[str, Any]:
        raw_total_s = max(1e-6, time.perf_counter() - self._start_wall)
        total_s = round(raw_total_s, 4)
        fps_effective = round(float(processed_frames) / raw_total_s, 2) if processed_frames > 0 else 0.0
        report = {
            "device": device,
            "total_seconds": total_s,
            "processed_frames": int(processed_frames),
            "fps_effective": fps_effective,
            "stages_seconds": dict(self.stage_seconds),
            "cpu_memory": _sample_cpu_memory(),
            "gpu": _sample_gpu(),
        }
        logger.info(
            "Telemetry | total=%.2fs | fps=%.2f | device=%s | stages=%s",
            total_s,
            fps_effective,
            device,
            self.stage_seconds,
        )
        return report
