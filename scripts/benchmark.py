#!/usr/bin/env python3
"""ANE benchmark for Qwen3.5-35B-A3B inference performance.

Measures tokens/sec (prefill and decode), ANE utilization,
memory usage, and optionally compares against CPU-only baseline.

Usage:
    python scripts/benchmark.py --model-dir models/Qwen3.5-35B-A3B
    python scripts/benchmark.py --model-dir models/Qwen3.5-35B-A3B --compare-cpu
    python scripts/benchmark.py --model-dir models/Qwen3.5-35B-A3B --quantization q4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    backend: str  # "ane", "cpu"
    quantization: str | None
    prompt_tokens: int
    generated_tokens: int
    prefill_time_ms: float
    decode_time_ms: float
    peak_memory_mb: float

    @property
    def prefill_tok_per_sec(self) -> float:
        if self.prefill_time_ms <= 0:
            return 0.0
        return self.prompt_tokens / (self.prefill_time_ms / 1000.0)

    @property
    def decode_tok_per_sec(self) -> float:
        if self.decode_time_ms <= 0:
            return 0.0
        return self.generated_tokens / (self.decode_time_ms / 1000.0)

    @property
    def time_to_first_token_ms(self) -> float:
        return self.prefill_time_ms

    @property
    def total_time_ms(self) -> float:
        return self.prefill_time_ms + self.decode_time_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen3.5-35B-A3B inference on ANE"
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to model directory",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=512,
        help="Number of prompt tokens to benchmark (default: 512)",
    )
    parser.add_argument(
        "--generate-tokens",
        type=int,
        default=128,
        help="Number of tokens to generate (default: 128)",
    )
    parser.add_argument(
        "--quantization",
        choices=["q4", "q8"],
        default=None,
        help="Weight quantization level",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=2,
        help="Number of warmup runs (default: 2)",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=5,
        help="Number of benchmark runs to average (default: 5)",
    )
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Also benchmark on CPU for comparison",
    )
    parser.add_argument(
        "--prompt-lengths",
        nargs="*",
        type=int,
        default=None,
        help="Multiple prompt lengths to test (overrides --prompt-tokens)",
    )
    return parser.parse_args()


def get_memory_mb() -> float:
    """Get current process memory usage in MB."""
    try:
        import resource

        rusage = resource.getrusage(resource.RUSAGE_SELF)
        return rusage.ru_maxrss / (1024 * 1024)  # macOS returns bytes
    except Exception:
        return 0.0


def run_benchmark(
    model_dir: str,
    prompt_tokens: int,
    generate_tokens: int,
    use_ane: bool,
    quantization: str | None,
) -> BenchmarkResult:
    """Run a single benchmark iteration."""
    from ane_train.inference.engine import InferenceConfig, InferenceEngine
    from ane_train.inference.generation import GenerationConfig, generate
    from ane_train.inference.tokenizer import Qwen35Tokenizer

    config = InferenceConfig(
        model_path=model_dir,
        quantization=quantization,
        use_ane=use_ane,
    )
    engine = InferenceEngine(config)
    engine.load()

    tokenizer = Qwen35Tokenizer(model_dir)

    # Create a dummy prompt of the desired length
    # Use repeated simple tokens for consistency
    dummy_text = "The quick brown fox jumps over the lazy dog. " * (prompt_tokens // 10 + 1)
    token_ids = tokenizer.encode(dummy_text)[:prompt_tokens]
    prompt_array = np.array(token_ids, dtype=np.int64)

    mem_before = get_memory_mb()

    # Prefill
    engine.reset()
    prefill_start = time.perf_counter()
    logits = engine.prefill(prompt_array)
    prefill_end = time.perf_counter()
    prefill_time = (prefill_end - prefill_start) * 1000.0

    # Decode
    gen_config = GenerationConfig(
        max_new_tokens=generate_tokens,
        temperature=0.0,  # Greedy for reproducibility
        do_sample=False,
        stop_token_ids=tokenizer.get_stop_token_ids(),
    )

    decode_start = time.perf_counter()
    generated = 0
    # Manual decode loop for precise measurement
    for _ in range(generate_tokens):
        token_id = int(np.argmax(logits))
        if token_id in set(tokenizer.get_stop_token_ids()):
            break
        logits = engine.decode_step(token_id)
        generated += 1
    decode_end = time.perf_counter()
    decode_time = (decode_end - decode_start) * 1000.0

    mem_after = get_memory_mb()
    peak_memory = max(mem_after, mem_before)

    return BenchmarkResult(
        backend="ane" if use_ane else "cpu",
        quantization=quantization,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated,
        prefill_time_ms=prefill_time,
        decode_time_ms=decode_time,
        peak_memory_mb=peak_memory,
    )


def print_results(
    results: list[BenchmarkResult],
    use_rich: bool,
    console: object,
) -> None:
    """Print benchmark results table."""
    if use_rich:
        from rich.table import Table

        table = Table(title="Benchmark Results")
        table.add_column("Backend", style="cyan")
        table.add_column("Quant", style="magenta")
        table.add_column("Prompt Tokens", justify="right")
        table.add_column("Gen Tokens", justify="right")
        table.add_column("Prefill tok/s", style="green", justify="right")
        table.add_column("Decode tok/s", style="green", justify="right")
        table.add_column("TTFT ms", style="yellow", justify="right")
        table.add_column("Total ms", style="yellow", justify="right")
        table.add_column("Memory MB", style="red", justify="right")

        for r in results:
            table.add_row(
                r.backend,
                r.quantization or "fp16",
                str(r.prompt_tokens),
                str(r.generated_tokens),
                f"{r.prefill_tok_per_sec:,.0f}",
                f"{r.decode_tok_per_sec:,.1f}",
                f"{r.time_to_first_token_ms:,.1f}",
                f"{r.total_time_ms:,.1f}",
                f"{r.peak_memory_mb:,.0f}",
            )

        console.print(table)

        # Print speedup if comparing
        ane_results = [r for r in results if r.backend == "ane"]
        cpu_results = [r for r in results if r.backend == "cpu"]
        if ane_results and cpu_results:
            ane = ane_results[0]
            cpu = cpu_results[0]
            if cpu.decode_tok_per_sec > 0:
                speedup = ane.decode_tok_per_sec / cpu.decode_tok_per_sec
                console.print(
                    f"\n[bold]ANE speedup:[/bold] {speedup:.1f}x decode, "
                    f"{ane.prefill_tok_per_sec / max(cpu.prefill_tok_per_sec, 1):.1f}x prefill"
                )
    else:
        print("\nBenchmark Results:")
        print(f"{'Backend':>8} {'Quant':>5} {'Prompt':>7} {'Gen':>5} "
              f"{'Prefill tok/s':>14} {'Decode tok/s':>13} {'TTFT ms':>8} "
              f"{'Total ms':>9} {'Mem MB':>7}")
        print("-" * 90)
        for r in results:
            print(f"{r.backend:>8} {(r.quantization or 'fp16'):>5} "
                  f"{r.prompt_tokens:>7} {r.generated_tokens:>5} "
                  f"{r.prefill_tok_per_sec:>14,.0f} {r.decode_tok_per_sec:>13,.1f} "
                  f"{r.time_to_first_token_ms:>8,.1f} {r.total_time_ms:>9,.1f} "
                  f"{r.peak_memory_mb:>7,.0f}")


def main() -> None:
    args = parse_args()

    try:
        from rich.console import Console

        console = Console()
        use_rich = True
    except ImportError:
        console = None
        use_rich = False

    prompt_lengths = args.prompt_lengths or [args.prompt_tokens]
    all_results: list[BenchmarkResult] = []

    for prompt_len in prompt_lengths:
        if use_rich:
            console.print(f"\n[bold]Benchmarking with {prompt_len} prompt tokens...[/bold]")
        else:
            print(f"\nBenchmarking with {prompt_len} prompt tokens...")

        # Warmup
        for i in range(args.warmup_runs):
            msg = f"  Warmup {i + 1}/{args.warmup_runs}..."
            if use_rich:
                console.print(f"[dim]{msg}[/dim]")
            else:
                print(msg)
            run_benchmark(
                args.model_dir, prompt_len, 16, True, args.quantization
            )

        # ANE benchmark
        ane_results: list[BenchmarkResult] = []
        for i in range(args.benchmark_runs):
            msg = f"  ANE run {i + 1}/{args.benchmark_runs}..."
            if use_rich:
                console.print(msg)
            else:
                print(msg)
            result = run_benchmark(
                args.model_dir,
                prompt_len,
                args.generate_tokens,
                True,
                args.quantization,
            )
            ane_results.append(result)

        # Average ANE results
        avg_ane = BenchmarkResult(
            backend="ane",
            quantization=args.quantization,
            prompt_tokens=prompt_len,
            generated_tokens=int(np.mean([r.generated_tokens for r in ane_results])),
            prefill_time_ms=float(np.mean([r.prefill_time_ms for r in ane_results])),
            decode_time_ms=float(np.mean([r.decode_time_ms for r in ane_results])),
            peak_memory_mb=float(np.max([r.peak_memory_mb for r in ane_results])),
        )
        all_results.append(avg_ane)

        # CPU comparison
        if args.compare_cpu:
            cpu_results: list[BenchmarkResult] = []
            for i in range(args.benchmark_runs):
                msg = f"  CPU run {i + 1}/{args.benchmark_runs}..."
                if use_rich:
                    console.print(msg)
                else:
                    print(msg)
                result = run_benchmark(
                    args.model_dir,
                    prompt_len,
                    args.generate_tokens,
                    False,
                    args.quantization,
                )
                cpu_results.append(result)

            avg_cpu = BenchmarkResult(
                backend="cpu",
                quantization=args.quantization,
                prompt_tokens=prompt_len,
                generated_tokens=int(np.mean([r.generated_tokens for r in cpu_results])),
                prefill_time_ms=float(np.mean([r.prefill_time_ms for r in cpu_results])),
                decode_time_ms=float(np.mean([r.decode_time_ms for r in cpu_results])),
                peak_memory_mb=float(np.max([r.peak_memory_mb for r in cpu_results])),
            )
            all_results.append(avg_cpu)

    print_results(all_results, use_rich, console)

    # Memory breakdown
    if use_rich:
        from ane_train.inference.kv_cache import HybridCache
        from ane_train.inference.engine import (
            NUM_LAYERS, NUM_KV_HEADS, ATTN_HEAD_DIM,
            DELTANET_V_HEADS, DELTANET_QK_HEADS, DELTANET_HEAD_DIM,
        )

        cache = HybridCache(
            num_layers=NUM_LAYERS,
            max_seq_len=prompt_lengths[0],
            num_kv_heads=NUM_KV_HEADS,
            attn_head_dim=ATTN_HEAD_DIM,
            deltanet_v_heads=DELTANET_V_HEADS,
            deltanet_qk_heads=DELTANET_QK_HEADS,
            deltanet_head_dim=DELTANET_HEAD_DIM,
        )
        breakdown = cache.memory_breakdown()
        console.print(f"\n[bold]Cache Memory Breakdown[/bold]")
        console.print(f"  KV cache ({breakdown['kv_cache_layers']} attn layers):      "
                      f"{breakdown['kv_cache_bytes'] / (1024**2):,.1f} MB")
        console.print(f"  Recurrent state ({breakdown['recurrent_state_layers']} DeltaNet layers): "
                      f"{breakdown['recurrent_state_bytes'] / (1024**2):,.1f} MB")
        console.print(f"  Total cache:         "
                      f"{breakdown['total_bytes'] / (1024**2):,.1f} MB")
        console.print()


if __name__ == "__main__":
    main()
