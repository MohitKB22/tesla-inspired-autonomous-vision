"""Prometheus-format metrics without a Prometheus client dependency.

The exposition format is simple enough to emit directly, and avoiding
``prometheus_client`` keeps the core install light. Counters and histograms are
process-local; in a multi-worker deployment scrape each worker or add a proper
client.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict

#: Latency histogram buckets in milliseconds, spanning GPU-fast to CPU-slow.
LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 200, 500, 1000, 2500, 5000)


class Metrics:
    """Thread-safe counters, gauges and histograms."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[str, list[float]] = defaultdict(list)
        self._started = time.time()

    @staticmethod
    def _key(labels: dict[str, str] | None) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((labels or {}).items()))

    def increment(self, name: str, value: float = 1.0, **labels: str) -> None:
        with self._lock:
            self._counters[(name, self._key(labels))] += value

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        with self._lock:
            self._gauges[(name, self._key(labels))] = value

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            samples = self._histograms[name]
            samples.append(value)
            # Bound memory: keep a recent window rather than every sample ever.
            if len(samples) > 10_000:
                del samples[: len(samples) - 10_000]

    def snapshot(self) -> dict[str, float]:
        """Flat view of current values, for the JSON debug endpoint."""
        with self._lock:
            result = {
                _render_name(name, labels): value
                for (name, labels), value in self._counters.items()
            }
            result.update({
                _render_name(name, labels): value
                for (name, labels), value in self._gauges.items()
            })
            for name, samples in self._histograms.items():
                if samples:
                    ordered = sorted(samples)
                    result[f"{name}_p50"] = _percentile(ordered, 50)
                    result[f"{name}_p95"] = _percentile(ordered, 95)
                    result[f"{name}_p99"] = _percentile(ordered, 99)
            return result

    def render_prometheus(self) -> str:
        """Render the OpenMetrics/Prometheus text exposition format."""
        lines: list[str] = []

        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = {k: list(v) for k, v in self._histograms.items()}

        lines.append("# HELP avp_uptime_seconds Seconds since process start.")
        lines.append("# TYPE avp_uptime_seconds gauge")
        lines.append(f"avp_uptime_seconds {time.time() - self._started:.3f}")

        emitted: set[str] = set()
        for (name, labels), value in sorted(counters.items()):
            if name not in emitted:
                lines.append(f"# TYPE {name} counter")
                emitted.add(name)
            lines.append(f"{_render_name(name, labels)} {value:g}")

        emitted.clear()
        for (name, labels), value in sorted(gauges.items()):
            if name not in emitted:
                lines.append(f"# TYPE {name} gauge")
                emitted.add(name)
            lines.append(f"{_render_name(name, labels)} {value:g}")

        for name, samples in sorted(histograms.items()):
            if not samples:
                continue
            lines.append(f"# TYPE {name} histogram")
            ordered = sorted(samples)
            cumulative = 0
            index = 0
            for bucket in LATENCY_BUCKETS_MS:
                while index < len(ordered) and ordered[index] <= bucket:
                    cumulative += 1
                    index += 1
                lines.append(f'{name}_bucket{{le="{bucket}"}} {cumulative}')
            lines.append(f'{name}_bucket{{le="+Inf"}} {len(ordered)}')
            lines.append(f"{name}_sum {sum(ordered):.3f}")
            lines.append(f"{name}_count {len(ordered)}")

        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        """Clear all state. Used by tests."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


def _render_name(name: str, labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return name
    rendered = ",".join(f'{key}="{_escape(value)}"' for key, value in labels)
    return f"{name}{{{rendered}}}"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _percentile(ordered: list[float], percentile: float) -> float:
    if not ordered:
        return 0.0
    index = round((percentile / 100.0) * (len(ordered) - 1))
    return ordered[max(0, min(index, len(ordered) - 1))]


#: Process-wide metrics registry.
metrics = Metrics()
