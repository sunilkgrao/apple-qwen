#!/usr/bin/env python3
"""Decode performance benchmark for Qwen3.5-35B-A3B.

Measures decode throughput (tok/s) with per-component timing breakdown.
Uses the Qwen35ForCausalLM model path (the production code path).

Usage:
  python scripts/benchmark_decode.py [--tokens N] [--warmup N]
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "qwen3.5-35b-a3b")
TEST_PROMPT = "Hello, I am Qwen"


def main():
    parser = argparse.ArgumentParser(description="Decode benchmark")
    parser.add_argument("--tokens", type=int, default=10, help="Tokens to generate")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup tokens")
    parser.add_argument("--profile", action="store_true", help="Per-layer profiling")
    args = parser.parse_args()

    print("=" * 60)
    print("Decode Performance Benchmark: Qwen3.5-35B-A3B")
    print("=" * 60)

    # Memory baseline
    import resource
    mem_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    print(f"Initial RSS: {mem_start:.2f}GB")

    # Load model
    print("\nLoading model...")
    t0 = time.perf_counter()

    from ane_train.model.config_loader import load_config_from_hf
    from ane_train.model.qwen_model import Qwen35ForCausalLM
    from ane_train.model.weight_loader import load_weights_into_model

    config = load_config_from_hf(MODEL_DIR)
    model = Qwen35ForCausalLM(config)
    load_weights_into_model(model, MODEL_DIR, config, dtype=np.float16, verbose=True)

    load_time = time.perf_counter() - t0
    mem_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    print(f"Model loaded in {load_time:.1f}s, RSS: {mem_loaded:.2f}GB")

    # Check pre-stacking
    moe_layer = model.model.layers[0].moe
    stacked = moe_layer.gate_up_stacked is not None
    print(f"Expert weights pre-stacked: {stacked}")

    # Tokenize
    print(f"\nTokenizing: '{TEST_PROMPT}'")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        input_ids = tokenizer.encode(TEST_PROMPT, return_tensors=None)
        if hasattr(input_ids, 'tolist'):
            input_ids = input_ids.tolist()
    except Exception:
        input_ids = [9906, 11, 358, 1097, 1229, 268]
        tokenizer = None
    print(f"  {len(input_ids)} tokens: {input_ids}")

    input_ids_np = np.array([input_ids], dtype=np.int64)

    # Prefill
    print(f"\nPrefill ({len(input_ids)} tokens)...")
    t0 = time.perf_counter()
    logits, _, delta_states, kv_caches = model(input_ids_np)
    prefill_time = time.perf_counter() - t0
    print(f"  Prefill: {prefill_time:.2f}s ({len(input_ids)/prefill_time:.1f} tok/s)")

    next_token = int(np.argmax(logits[0, -1, :]))
    generated = list(input_ids) + [next_token]
    positions_base = len(input_ids)

    # Decode benchmark
    total_tokens = args.warmup + args.tokens
    print(f"\nDecode: {args.warmup} warmup + {args.tokens} measured tokens")

    decode_times = []
    component_times = {"moe": [], "delta_net": [], "attention": [], "other": []}

    for i in range(total_tokens):
        token_input = np.array([[next_token]], dtype=np.int64)
        positions = np.array([positions_base + i], dtype=np.int64)

        t_start = time.perf_counter()
        logits, _, delta_states, kv_caches = model(
            token_input, positions=positions,
            delta_net_states=delta_states,
            kv_caches=kv_caches,
        )
        t_end = time.perf_counter()

        decode_time = t_end - t_start
        next_token = int(np.argmax(logits[0, -1, :]))
        generated.append(next_token)

        if i >= args.warmup:
            decode_times.append(decode_time)

        if tokenizer:
            tok_text = tokenizer.decode([next_token])
        else:
            tok_text = f"id={next_token}"

        phase = "warmup" if i < args.warmup else "measured"
        print(f"  [{phase}] Token {i}: {decode_time*1000:.0f}ms  '{tok_text}'")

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

        print(f"  Decode tok/s:  {tok_per_sec:.1f}")
        print(f"  Avg latency:   {avg_ms:.0f}ms (+/- {std_ms:.0f}ms)")
        print(f"  Min latency:   {min_ms:.0f}ms")
        print(f"  Max latency:   {max_ms:.0f}ms")
        print(f"  Tokens gen:    {len(decode_times)}")

        # Theoretical limit
        active_params_gb = 6.8  # ~3.4B params at fp16
        mem_bw_gbs = 400  # M3 Max
        theoretical_tps = mem_bw_gbs / active_params_gb
        efficiency = tok_per_sec / theoretical_tps * 100
        print(f"\n  Theoretical:   {theoretical_tps:.0f} tok/s (400 GB/s / {active_params_gb}GB)")
        print(f"  Efficiency:    {efficiency:.1f}%")
    else:
        print("  No measured tokens!")

    # Generated text
    if tokenizer:
        print(f"\n  Generated: '{tokenizer.decode(generated)}'")

    mem_final = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    print(f"\n  Final RSS: {mem_final:.2f}GB")


if __name__ == "__main__":
    main()
