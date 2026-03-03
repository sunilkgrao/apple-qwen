#!/usr/bin/env python3
"""MLX decode benchmark for Qwen3.5-35B-A3B.

Measures decode throughput (tok/s) using the MLX backend on Apple Silicon GPU.
Supports int4 quantization and comparison with numpy baseline.

Usage:
  python scripts/benchmark_mlx_decode.py --tokens 20
  python scripts/benchmark_mlx_decode.py --verify
"""

import argparse
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "qwen3.5-35b-a3b")
TEST_PROMPT = "Hello, I am Qwen"


def get_tokenizer_and_ids(prompt: str):
    """Get tokenizer and encode prompt."""
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        input_ids = tokenizer.encode(prompt)
        if hasattr(input_ids, 'tolist'):
            input_ids = input_ids.tolist()
        return tokenizer, input_ids
    except Exception:
        return None, [9906, 11, 358, 1097, 1229, 268]


def benchmark_mlx(args):
    """Run MLX decode benchmark."""
    from ane_train.model.config_loader import load_config_from_hf
    from ane_train.inference.mlx_decode import load_mlx_weights, MLXDecoder

    print("=" * 60)
    print("MLX Decode Benchmark: Qwen3.5-35B-A3B")
    print("=" * 60)
    print(f"MLX version: {mx.__version__}")
    print(f"Device: {mx.default_device()}")

    # Memory baseline
    import resource
    mem_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
    print(f"Initial RSS: {mem_start:.2f}GB")

    # Load model
    print("\nLoading model...")
    t0 = time.perf_counter()

    config = load_config_from_hf(MODEL_DIR)
    model = load_mlx_weights(MODEL_DIR, config)

    load_time = time.perf_counter() - t0
    mem_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
    print(f"Model loaded in {load_time:.1f}s, RSS: {mem_loaded:.2f}GB")

    # Quantize if requested
    if args.quantize:
        from ane_train.inference.mlx_decode import quantize_model
        print(f"\nQuantizing to int{args.bits} (group_size={args.group_size})...")
        t0 = time.perf_counter()
        quantize_model(model, bits=args.bits, group_size=args.group_size)
        quant_time = time.perf_counter() - t0
        mem_quant = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
        print(f"Quantized in {quant_time:.1f}s, RSS: {mem_quant:.2f}GB")

    use_compile = not args.no_compile
    decoder = MLXDecoder(model, config, use_compile=use_compile)
    print(f"\nmx.compile: {'enabled' if use_compile else 'disabled'}")

    # Tokenize
    tokenizer, input_ids = get_tokenizer_and_ids(TEST_PROMPT)
    print(f"\nPrompt: '{TEST_PROMPT}' ({len(input_ids)} tokens)")

    # Prefill
    print(f"\nPrefill ({len(input_ids)} tokens)...")
    t0 = time.perf_counter()
    logits, delta_states, kv_caches = decoder.prefill(input_ids)
    prefill_time = time.perf_counter() - t0
    print(f"  Prefill: {prefill_time:.2f}s ({len(input_ids) / prefill_time:.1f} tok/s)")

    next_token = int(mx.argmax(logits, axis=-1).item())
    pos = len(input_ids)

    # Decode benchmark
    total_tokens = args.warmup + args.tokens
    print(f"\nDecode: {args.warmup} warmup + {args.tokens} measured tokens")

    decode_times = []
    generated = [next_token]

    for i in range(total_tokens):
        t_start = time.perf_counter()
        logits, delta_states, kv_caches = decoder.decode_step(
            next_token, pos + i, delta_states, kv_caches
        )
        t_end = time.perf_counter()

        decode_time = t_end - t_start
        next_token = int(mx.argmax(logits, axis=-1).item())
        generated.append(next_token)

        if i >= args.warmup:
            decode_times.append(decode_time)

        if tokenizer:
            tok_text = tokenizer.decode([next_token])
        else:
            tok_text = f"id={next_token}"

        phase = "warmup" if i < args.warmup else "measured"
        print(f"  [{phase}] Token {i}: {decode_time * 1000:.0f}ms  '{tok_text}'")

    # Results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    if decode_times:
        avg_ms = np.mean(decode_times) * 1000
        std_ms = np.std(decode_times) * 1000
        min_ms = np.min(decode_times) * 1000
        max_ms = np.max(decode_times) * 1000
        tok_per_sec = 1.0 / np.mean(decode_times)

        print(f"  Backend:       MLX {'int' + str(args.bits) if args.quantize else 'fp16'}")
        print(f"  Decode tok/s:  {tok_per_sec:.1f}")
        print(f"  Avg latency:   {avg_ms:.0f}ms (+/- {std_ms:.0f}ms)")
        print(f"  Min latency:   {min_ms:.0f}ms")
        print(f"  Max latency:   {max_ms:.0f}ms")
        print(f"  Tokens gen:    {len(decode_times)}")

        # Theoretical limit
        if args.quantize and args.bits == 4:
            active_params_gb = 1.7  # ~3.4B params at int4
        else:
            active_params_gb = 6.8  # ~3.4B params at fp16
        mem_bw_gbs = 400  # M3 Max
        theoretical_tps = mem_bw_gbs / active_params_gb
        efficiency = tok_per_sec / theoretical_tps * 100
        print(f"\n  Theoretical:   {theoretical_tps:.0f} tok/s (400 GB/s / {active_params_gb}GB)")
        print(f"  Efficiency:    {efficiency:.1f}%")

    if tokenizer:
        full_text = tokenizer.decode(input_ids + generated)
        print(f"\n  Generated: '{full_text}'")

    mem_final = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
    print(f"\n  Final RSS: {mem_final:.2f}GB")


def verify_correctness(args):
    """Compare MLX logits against numpy model for correctness."""
    from ane_train.model.config_loader import load_config_from_hf
    from ane_train.model.qwen_model import Qwen35ForCausalLM
    from ane_train.model.weight_loader import load_weights_into_model
    from ane_train.inference.mlx_decode import load_mlx_weights, MLXDecoder

    print("=" * 60)
    print("Correctness Verification: MLX vs NumPy")
    print("=" * 60)

    config = load_config_from_hf(MODEL_DIR)
    _, input_ids = get_tokenizer_and_ids(TEST_PROMPT)
    print(f"Prompt tokens: {input_ids}")

    # NumPy model
    print("\nLoading numpy model...")
    np_model = Qwen35ForCausalLM(config)
    load_weights_into_model(np_model, MODEL_DIR, config, dtype=np.float32, verbose=False)

    input_ids_np = np.array([input_ids], dtype=np.int64)
    np_logits, _, np_ds, np_kv = np_model(input_ids_np)
    np_logits_last = np_logits[0, -1, :]

    # MLX model
    print("Loading MLX model...")
    mlx_model = load_mlx_weights(MODEL_DIR, config)
    decoder = MLXDecoder(mlx_model, config)
    mlx_logits, mlx_ds, mlx_kv = decoder.prefill(input_ids)
    mlx_logits_np = np.array(mlx_logits[0])

    # Compare
    print("\nComparing prefill logits...")
    np_top5 = np.argsort(-np_logits_last)[:5]
    mlx_top5 = np.argsort(-mlx_logits_np)[:5]

    print(f"  NumPy top-5: {np_top5.tolist()}")
    print(f"  MLX   top-5: {mlx_top5.tolist()}")

    max_diff = np.max(np.abs(np_logits_last - mlx_logits_np))
    mean_diff = np.mean(np.abs(np_logits_last - mlx_logits_np))
    cos_sim = np.dot(np_logits_last, mlx_logits_np) / (
        np.linalg.norm(np_logits_last) * np.linalg.norm(mlx_logits_np) + 1e-9
    )

    print(f"\n  Max abs diff:  {max_diff:.6f}")
    print(f"  Mean abs diff: {mean_diff:.6f}")
    print(f"  Cosine sim:    {cos_sim:.6f}")

    if cos_sim > 0.99:
        print("\n  PASS: Logits match (cosine sim > 0.99)")
    elif cos_sim > 0.95:
        print("\n  WARN: Logits approximately match (cosine sim > 0.95)")
    else:
        print("\n  FAIL: Logits diverge significantly")

    # Compare one decode step
    print("\nComparing one decode step...")
    np_next = int(np.argmax(np_logits_last))
    np_token = np.array([[np_next]], dtype=np.int64)
    np_pos = np.array([len(input_ids)], dtype=np.int64)
    np_logits2, _, _, _ = np_model(np_token, positions=np_pos,
                                    delta_net_states=np_ds, kv_caches=np_kv)
    np_logits2_last = np_logits2[0, -1, :]

    mlx_logits2, _, _ = decoder.decode_step(np_next, len(input_ids), mlx_ds, mlx_kv)
    mlx_logits2_np = np.array(mlx_logits2[0])

    max_diff2 = np.max(np.abs(np_logits2_last - mlx_logits2_np))
    cos_sim2 = np.dot(np_logits2_last, mlx_logits2_np) / (
        np.linalg.norm(np_logits2_last) * np.linalg.norm(mlx_logits2_np) + 1e-9
    )
    print(f"  Max abs diff:  {max_diff2:.6f}")
    print(f"  Cosine sim:    {cos_sim2:.6f}")

    if cos_sim2 > 0.99:
        print("  PASS")
    else:
        print("  WARN: Decode step logits diverge")



def main():
    parser = argparse.ArgumentParser(description="MLX decode benchmark")
    parser.add_argument("--tokens", type=int, default=10, help="Tokens to generate")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup tokens")
    parser.add_argument("--verify", action="store_true", help="Verify correctness vs numpy")
    parser.add_argument("--quantize", action="store_true", help="Enable int4 quantization")
    parser.add_argument("--bits", type=int, default=4, help="Quantization bits (4 or 8)")
    parser.add_argument("--group-size", type=int, default=64, help="Quantization group size")
    parser.add_argument("--no-compile", action="store_true", help="Disable mx.compile")
    args = parser.parse_args()

    if args.verify:
        verify_correctness(args)
    else:
        benchmark_mlx(args)


if __name__ == "__main__":
    main()
