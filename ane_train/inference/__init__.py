"""Inference engine for ANE-accelerated Qwen3.5-35B-A3B.

Provides prefill/decode phases, hybrid KV cache + recurrent state
management, token generation strategies, and tokenizer wrapping.
"""

from ane_train.inference.engine import InferenceEngine, InferenceConfig
from ane_train.inference.kv_cache import HybridCache, KVCacheLayer, RecurrentStateLayer
from ane_train.inference.generation import (
    GenerationConfig,
    generate,
    greedy_decode,
    sample_top_k,
    sample_top_p,
)
from ane_train.inference.tokenizer import Qwen35Tokenizer

__all__ = [
    "InferenceEngine",
    "InferenceConfig",
    "HybridCache",
    "KVCacheLayer",
    "RecurrentStateLayer",
    "GenerationConfig",
    "generate",
    "greedy_decode",
    "sample_top_k",
    "sample_top_p",
    "Qwen35Tokenizer",
]
