"""Runtime resource monitor using psutil.

Captures CPU and memory samples during MAS execution.
GPU monitoring is supported when pynvml or GPUtil is installed.

Usage:
    monitor = ResourceMonitor(interval_ms=500)
    monitor.start()
    # ... run MAS example ...
    samples = monitor.stop()
    summary = monitor.get_summary()
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any


class ResourceMonitor:
    """Background thread that samples CPU and memory via psutil.

    Falls back gracefully if psutil is not installed.
    GPU monitoring is optional (requires pynvml or GPUtil).
    """

    def __init__(self, interval_ms: int = 500) -> None:
        self._interval = interval_ms / 1000.0
        self._running = False
        self._thread: threading.Thread | None = None
        self._cpu_samples: list[float] = []
        self._memory_samples_mb: list[float] = []
        self._gpu_samples: list[dict[str, float]] = []
        self._psutil_available = False
        self._gpu_available = False

        # Check optional dependencies
        try:
            import psutil  # noqa: F401
            self._psutil_available = True
        except ImportError:
            pass

        try:
            import pynvml  # noqa: F401
            self._gpu_available = True
        except ImportError:
            try:
                import GPUtil  # noqa: F401
                self._gpu_available = True
            except ImportError:
                pass

    def start(self) -> None:
        """Start sampling in a background thread."""
        if not self._psutil_available:
            return
        self._running = True
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """Stop sampling and return collected samples."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

        result: dict[str, Any] = {
            "cpu_samples": self._cpu_samples,
            "memory_samples_mb": self._memory_samples_mb,
            "interval_ms": int(self._interval * 1000),
            "sample_count": len(self._cpu_samples),
        }

        if self._gpu_samples:
            result["gpu_samples"] = self._gpu_samples

        return result

    def get_summary(self) -> dict[str, Any]:
        """Return aggregate resource utilization summary."""
        summary: dict[str, Any] = {
            "psutil_available": self._psutil_available,
            "gpu_available": self._gpu_available,
        }

        if self._cpu_samples:
            summary["avg_cpu_percent"] = round(sum(self._cpu_samples) / len(self._cpu_samples), 2)
            summary["peak_cpu_percent"] = round(max(self._cpu_samples), 2)

        if self._memory_samples_mb:
            summary["avg_memory_mb"] = round(sum(self._memory_samples_mb) / len(self._memory_samples_mb), 2)
            summary["peak_memory_mb"] = round(max(self._memory_samples_mb), 2)

        if self._gpu_samples:
            gpu_utils = [s.get("gpu_utilization", 0) for s in self._gpu_samples]
            gpu_mems = [s.get("memory_used_mb", 0) for s in self._gpu_samples]
            summary["avg_gpu_utilization_percent"] = round(sum(gpu_utils) / len(gpu_utils), 2)
            summary["peak_gpu_utilization_percent"] = round(max(gpu_utils), 2)
            summary["avg_gpu_memory_mb"] = round(sum(gpu_mems) / len(gpu_mems), 2)
            summary["peak_gpu_memory_mb"] = round(max(gpu_mems), 2)

        return summary

    def _sample_loop(self) -> None:
        """Main sampling loop running in a background thread."""
        import psutil

        process = psutil.Process(os.getpid())

        # Initialize GPU if available
        nvml_handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except (ImportError, Exception):
            pass

        while self._running:
            try:
                # CPU
                cpu_percent = process.cpu_percent(interval=None)
                self._cpu_samples.append(cpu_percent)

                # Memory
                mem_info = process.memory_info()
                self._memory_samples_mb.append(mem_info.rss / (1024 * 1024))

                # GPU
                if nvml_handle is not None:
                    try:
                        import pynvml
                        util = pynvml.nvmlDeviceGetUtilizationRates(nvml_handle)
                        mem = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle)
                        self._gpu_samples.append({
                            "gpu_utilization": util.gpu,
                            "memory_used_mb": mem.used / (1024 * 1024),
                            "memory_total_mb": mem.total / (1024 * 1024),
                        })
                    except Exception:
                        pass

            except Exception:
                pass

            time.sleep(self._interval)

        # Cleanup GPU
        if nvml_handle is not None:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass
