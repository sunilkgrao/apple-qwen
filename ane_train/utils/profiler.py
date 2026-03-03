"""ANE profiler for measuring inference performance.

Tracks TFLOPS sustained, kernel dispatch count, memory bandwidth,
per-layer latency, and provides formatted reports.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LayerTiming:
    """Timing data for a single layer."""

    layer_idx: int
    layer_kind: str  # "attention", "deltanet"
    component: str  # "qkv", "attn", "deltanet_recurrence", "moe_routing", "expert", "output"
    duration_ms: float
    flops: int = 0


@dataclass
class ProfileReport:
    """Aggregated profiling report."""

    total_tokens: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    prefill_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    total_time_ms: float = 0.0
    peak_memory_bytes: int = 0
    layer_timings: list[LayerTiming] = field(default_factory=list)
    kernel_dispatch_count: int = 0

    @property
    def prefill_tokens_per_sec(self) -> float:
        """Prefill throughput in tokens/sec."""
        if self.prefill_time_ms <= 0:
            return 0.0
        return self.prefill_tokens / (self.prefill_time_ms / 1000.0)

    @property
    def decode_tokens_per_sec(self) -> float:
        """Decode throughput in tokens/sec."""
        if self.decode_time_ms <= 0:
            return 0.0
        return self.decode_tokens / (self.decode_time_ms / 1000.0)

    @property
    def total_flops(self) -> int:
        """Total FLOPs across all layer timings."""
        return sum(t.flops for t in self.layer_timings)

    @property
    def tflops_sustained(self) -> float:
        """Sustained TFLOPS (trillion floating point operations per second)."""
        if self.total_time_ms <= 0:
            return 0.0
        return self.total_flops / (self.total_time_ms / 1000.0) / 1e12

    @property
    def memory_bandwidth_gbps(self) -> float:
        """Estimated memory bandwidth utilization in GB/s.

        Rough estimate based on weight reads during inference.
        """
        if self.total_time_ms <= 0:
            return 0.0
        # Approximate: model weights read once per token during decode
        # Qwen3.5-35B-A3B active params ~3B, at fp16 = ~6GB per forward pass
        bytes_per_forward = 6e9  # 6 GB active params
        total_forwards = self.prefill_tokens + self.decode_tokens
        total_bytes = total_forwards * bytes_per_forward
        return total_bytes / (self.total_time_ms / 1000.0) / 1e9


class ANEProfiler:
    """Profiler for ANE inference performance.

    Usage:
        profiler = ANEProfiler()
        profiler.start_prefill(num_tokens)
        # ... run prefill ...
        profiler.end_prefill()
        profiler.start_decode()
        # ... run decode loop ...
        profiler.record_token()
        profiler.end_decode()
        report = profiler.report()
        profiler.print_report(report)
    """

    def __init__(self) -> None:
        self._report = ProfileReport()
        self._phase: str | None = None
        self._phase_start: float = 0.0
        self._layer_timings: list[LayerTiming] = []
        self._kernel_count: int = 0
        self._layer_start: float = 0.0
        self._peak_memory: int = 0

    def start_prefill(self, num_tokens: int) -> None:
        """Mark start of prefill phase."""
        self._phase = "prefill"
        self._phase_start = time.perf_counter()
        self._report.prefill_tokens = num_tokens

    def end_prefill(self) -> None:
        """Mark end of prefill phase."""
        elapsed = (time.perf_counter() - self._phase_start) * 1000.0
        self._report.prefill_time_ms = elapsed
        self._phase = None

    def start_decode(self) -> None:
        """Mark start of decode phase."""
        self._phase = "decode"
        self._phase_start = time.perf_counter()
        self._report.decode_tokens = 0

    def end_decode(self) -> None:
        """Mark end of decode phase."""
        elapsed = (time.perf_counter() - self._phase_start) * 1000.0
        self._report.decode_time_ms = elapsed
        self._phase = None

    def record_token(self) -> None:
        """Record generation of one decode token."""
        self._report.decode_tokens += 1

    def start_layer(self, layer_idx: int, layer_kind: str, component: str) -> None:
        """Start timing a layer component."""
        self._layer_start = time.perf_counter()

    def end_layer(
        self,
        layer_idx: int,
        layer_kind: str,
        component: str,
        flops: int = 0,
    ) -> None:
        """End timing a layer component and record it."""
        elapsed = (time.perf_counter() - self._layer_start) * 1000.0
        self._layer_timings.append(
            LayerTiming(
                layer_idx=layer_idx,
                layer_kind=layer_kind,
                component=component,
                duration_ms=elapsed,
                flops=flops,
            )
        )

    def record_kernel_dispatch(self) -> None:
        """Record an ANE kernel dispatch."""
        self._kernel_count += 1

    def record_memory(self, bytes_used: int) -> None:
        """Record current memory usage, tracking peak."""
        self._peak_memory = max(self._peak_memory, bytes_used)

    def report(self) -> ProfileReport:
        """Generate the profile report."""
        self._report.total_tokens = (
            self._report.prefill_tokens + self._report.decode_tokens
        )
        self._report.total_time_ms = (
            self._report.prefill_time_ms + self._report.decode_time_ms
        )
        self._report.layer_timings = list(self._layer_timings)
        self._report.kernel_dispatch_count = self._kernel_count
        self._report.peak_memory_bytes = self._peak_memory
        return self._report

    def reset(self) -> None:
        """Reset all profiling data."""
        self._report = ProfileReport()
        self._layer_timings.clear()
        self._kernel_count = 0
        self._peak_memory = 0

    @staticmethod
    def print_report(report: ProfileReport) -> None:
        """Print a formatted profiling report using rich.

        Args:
            report: The profile report to display.
        """
        try:
            from rich.console import Console
            from rich.table import Table
            from rich.panel import Panel

            console = Console()
        except ImportError:
            # Fallback to plain text
            _print_report_plain(report)
            return

        # Header
        console.print()
        console.print(
            Panel.fit(
                "[bold]ANE Inference Profile Report[/bold]",
                border_style="blue",
            )
        )

        # Throughput table
        throughput = Table(title="Throughput")
        throughput.add_column("Metric", style="cyan")
        throughput.add_column("Value", style="green", justify="right")

        throughput.add_row("Prefill tokens", str(report.prefill_tokens))
        throughput.add_row(
            "Prefill speed", f"{report.prefill_tokens_per_sec:,.0f} tok/s"
        )
        throughput.add_row(
            "Prefill latency", f"{report.prefill_time_ms:,.1f} ms"
        )
        throughput.add_row("Decode tokens", str(report.decode_tokens))
        throughput.add_row(
            "Decode speed", f"{report.decode_tokens_per_sec:,.1f} tok/s"
        )
        throughput.add_row(
            "Decode latency", f"{report.decode_time_ms:,.1f} ms"
        )
        throughput.add_row(
            "Total time", f"{report.total_time_ms:,.1f} ms"
        )
        console.print(throughput)

        # Performance table
        perf = Table(title="Performance")
        perf.add_column("Metric", style="cyan")
        perf.add_column("Value", style="green", justify="right")

        perf.add_row("Sustained TFLOPS", f"{report.tflops_sustained:,.2f}")
        perf.add_row(
            "Memory bandwidth", f"{report.memory_bandwidth_gbps:,.1f} GB/s"
        )
        perf.add_row("ANE kernel dispatches", str(report.kernel_dispatch_count))
        perf.add_row(
            "Peak memory",
            f"{report.peak_memory_bytes / (1024**3):,.2f} GB",
        )
        console.print(perf)

        # Per-layer breakdown (aggregated by component)
        if report.layer_timings:
            component_times: dict[str, list[float]] = defaultdict(list)
            for timing in report.layer_timings:
                key = f"{timing.layer_kind}/{timing.component}"
                component_times[key].append(timing.duration_ms)

            layer_table = Table(title="Layer Breakdown (aggregated)")
            layer_table.add_column("Component", style="cyan")
            layer_table.add_column("Count", justify="right")
            layer_table.add_column("Total ms", style="green", justify="right")
            layer_table.add_column("Avg ms", style="yellow", justify="right")
            layer_table.add_column("Max ms", style="red", justify="right")

            for key in sorted(component_times.keys()):
                times = component_times[key]
                layer_table.add_row(
                    key,
                    str(len(times)),
                    f"{sum(times):,.2f}",
                    f"{np.mean(times):,.2f}",
                    f"{max(times):,.2f}",
                )

            console.print(layer_table)

        console.print()


def _print_report_plain(report: ProfileReport) -> None:
    """Fallback plain-text report printer."""
    print("\n=== ANE Inference Profile Report ===\n")
    print(f"Prefill: {report.prefill_tokens} tokens in {report.prefill_time_ms:.1f} ms "
          f"({report.prefill_tokens_per_sec:,.0f} tok/s)")
    print(f"Decode:  {report.decode_tokens} tokens in {report.decode_time_ms:.1f} ms "
          f"({report.decode_tokens_per_sec:.1f} tok/s)")
    print(f"Total:   {report.total_time_ms:.1f} ms")
    print(f"\nSustained TFLOPS: {report.tflops_sustained:.2f}")
    print(f"Memory bandwidth: {report.memory_bandwidth_gbps:.1f} GB/s")
    print(f"ANE dispatches:   {report.kernel_dispatch_count}")
    print(f"Peak memory:      {report.peak_memory_bytes / (1024**3):.2f} GB")
    print()
