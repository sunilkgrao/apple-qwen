"""Token generation strategies for Qwen3.5-35B-A3B inference.

Supports greedy decoding, top-k sampling, top-p (nucleus) sampling,
temperature scaling, repetition penalty, and streaming output.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ane_train.inference.engine import InferenceEngine
    from ane_train.inference.tokenizer import Qwen35Tokenizer


@dataclass
class GenerationConfig:
    """Configuration for token generation."""

    max_new_tokens: int = 2048
    temperature: float = 0.7
    top_k: int = 20
    top_p: float = 0.8
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    stop_token_ids: list[int] = field(default_factory=list)
    do_sample: bool = True
    seed: int | None = None


def greedy_decode(logits: np.ndarray) -> int:
    """Select the token with the highest logit.

    Args:
        logits: Logits of shape [vocab_size].

    Returns:
        Token ID with the highest probability.
    """
    return int(np.argmax(logits))


def sample_top_k(
    logits: np.ndarray,
    k: int,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample from the top-k tokens.

    Args:
        logits: Logits of shape [vocab_size].
        k: Number of top tokens to consider.
        temperature: Temperature for softmax scaling.
        rng: Random number generator.

    Returns:
        Sampled token ID.
    """
    if rng is None:
        rng = np.random.default_rng()

    logits = logits.astype(np.float32)

    if temperature != 1.0 and temperature > 0:
        logits = logits / temperature

    # Get top-k indices
    if k > 0 and k < len(logits):
        top_k_indices = np.argpartition(logits, -k)[-k:]
        top_k_logits = logits[top_k_indices]
    else:
        top_k_indices = np.arange(len(logits))
        top_k_logits = logits

    # Softmax over top-k
    probs = _softmax(top_k_logits)

    # Sample
    idx = rng.choice(len(top_k_indices), p=probs)
    return int(top_k_indices[idx])


def sample_top_p(
    logits: np.ndarray,
    p: float,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample using nucleus (top-p) sampling.

    Selects the smallest set of tokens whose cumulative probability
    exceeds p, then samples from that set.

    Args:
        logits: Logits of shape [vocab_size].
        p: Cumulative probability threshold.
        temperature: Temperature for softmax scaling.
        rng: Random number generator.

    Returns:
        Sampled token ID.
    """
    if rng is None:
        rng = np.random.default_rng()

    logits = logits.astype(np.float32)

    if temperature != 1.0 and temperature > 0:
        logits = logits / temperature

    # Sort by descending probability
    sorted_indices = np.argsort(logits)[::-1]
    sorted_logits = logits[sorted_indices]

    # Compute cumulative probabilities
    probs = _softmax(sorted_logits)
    cumulative = np.cumsum(probs)

    # Find cutoff
    cutoff_idx = np.searchsorted(cumulative, p) + 1
    cutoff_idx = min(cutoff_idx, len(probs))

    # Re-normalize
    selected_probs = probs[:cutoff_idx]
    selected_probs = selected_probs / selected_probs.sum()
    selected_indices = sorted_indices[:cutoff_idx]

    # Sample
    idx = rng.choice(len(selected_indices), p=selected_probs)
    return int(selected_indices[idx])


def _apply_repetition_penalty(
    logits: np.ndarray,
    generated_ids: list[int],
    penalty: float,
) -> np.ndarray:
    """Apply repetition penalty to logits.

    Tokens that have already been generated get their logits divided
    (if positive) or multiplied (if negative) by the penalty factor.

    Args:
        logits: Logits of shape [vocab_size].
        generated_ids: List of previously generated token IDs.
        penalty: Penalty factor (1.0 = no penalty).

    Returns:
        Penalized logits.
    """
    if penalty == 1.0 or not generated_ids:
        return logits

    logits = logits.copy()
    unique_ids = set(generated_ids)
    for token_id in unique_ids:
        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty
    return logits


def _apply_presence_penalty(
    logits: np.ndarray,
    generated_ids: list[int],
    penalty: float,
) -> np.ndarray:
    """Apply presence penalty to logits.

    Subtracts a flat penalty from the logits of tokens that have appeared.

    Args:
        logits: Logits of shape [vocab_size].
        generated_ids: List of previously generated token IDs.
        penalty: Presence penalty value (0.0 = no penalty).

    Returns:
        Penalized logits.
    """
    if penalty == 0.0 or not generated_ids:
        return logits

    logits = logits.copy()
    unique_ids = set(generated_ids)
    for token_id in unique_ids:
        logits[token_id] -= penalty
    return logits


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    logits = logits - logits.max()
    exp_logits = np.exp(logits)
    return exp_logits / (exp_logits.sum() + 1e-8)


def _select_token(
    logits: np.ndarray,
    config: GenerationConfig,
    rng: np.random.Generator,
) -> int:
    """Select next token based on generation config."""
    if not config.do_sample or config.temperature == 0:
        return greedy_decode(logits)

    # Apply top-p first, then top-k within that (standard ordering)
    if config.top_p < 1.0:
        return sample_top_p(logits, config.top_p, config.temperature, rng)
    elif config.top_k > 0:
        return sample_top_k(logits, config.top_k, config.temperature, rng)
    else:
        # Pure temperature sampling
        return sample_top_k(logits, 0, config.temperature, rng)


def generate(
    engine: InferenceEngine,
    tokenizer: Qwen35Tokenizer,
    prompt: str,
    config: GenerationConfig | None = None,
) -> Generator[str, None, None]:
    """Generate text token by token, yielding decoded strings.

    This is the main generation entrypoint. It handles:
    1. Encoding the prompt
    2. Prefilling (processing prompt in parallel)
    3. Autoregressive decoding with streaming output

    Args:
        engine: Loaded inference engine.
        tokenizer: Tokenizer for encoding/decoding.
        prompt: Input text prompt.
        config: Generation parameters.

    Yields:
        Decoded text strings as tokens are generated.
    """
    if config is None:
        config = GenerationConfig()

    rng = np.random.default_rng(config.seed)

    # Encode prompt
    token_ids = tokenizer.encode(prompt)
    prompt_ids = np.array(token_ids, dtype=np.int64)

    # Build stop token set
    stop_ids = set(config.stop_token_ids)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        stop_ids.add(eos_id)

    # Reset engine state for new generation
    engine.reset()

    # Prefill: process prompt tokens in parallel
    logits = engine.prefill(prompt_ids)

    # Decode: generate tokens autoregressively
    generated_ids: list[int] = []

    for _ in range(config.max_new_tokens):
        # Apply penalties
        if config.repetition_penalty != 1.0:
            logits = _apply_repetition_penalty(
                logits, generated_ids, config.repetition_penalty
            )
        if config.presence_penalty != 0.0:
            logits = _apply_presence_penalty(
                logits, generated_ids, config.presence_penalty
            )

        # Select next token
        token_id = _select_token(logits, config, rng)

        # Check stop condition
        if token_id in stop_ids:
            break

        generated_ids.append(token_id)

        # Decode and yield the new token text
        token_text = tokenizer.decode([token_id])
        yield token_text

        # Get logits for next token
        logits = engine.decode_step(token_id)


def generate_text(
    engine: InferenceEngine,
    tokenizer: Qwen35Tokenizer,
    prompt: str,
    config: GenerationConfig | None = None,
) -> str:
    """Generate complete text (non-streaming).

    Args:
        engine: Loaded inference engine.
        tokenizer: Tokenizer for encoding/decoding.
        prompt: Input text prompt.
        config: Generation parameters.

    Returns:
        Complete generated text.
    """
    return "".join(generate(engine, tokenizer, prompt, config))
