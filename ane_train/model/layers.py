"""Common layers: RMSNorm, RoPE, SwiGLU, embeddings.

All layers operate on numpy arrays (fp32 on CPU). For ANE execution,
the MIL compilation path translates these operations into ANE kernels.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ane_train.model.config import Qwen35Config


class RMSNorm:
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.eps = eps
        self.dim = dim
        self.weight = np.ones(dim, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # x: [..., dim]
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return (x / rms) * self.weight


class RotaryEmbedding:
    """Rotary Position Embedding (RoPE) with partial rotation.

    Only the first `rotary_dim` dimensions of each head are rotated.
    Uses rope_theta=10M as configured for Qwen3.5.
    """

    def __init__(self, head_dim: int, rotary_dim: int, theta: float = 10_000_000.0,
                 max_seq_len: int = 8192) -> None:
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = theta
        self._build_cache(max_seq_len)

    def _build_cache(self, max_seq_len: int) -> None:
        freqs = 1.0 / (self.theta ** (np.arange(0, self.rotary_dim, 2, dtype=np.float64) / self.rotary_dim))
        t = np.arange(max_seq_len, dtype=np.float64)
        angles = np.outer(t, freqs)  # [seq, rotary_dim/2]
        self.cos_cache = np.cos(angles).astype(np.float32)
        self.sin_cache = np.sin(angles).astype(np.float32)
        self._max_cached = max_seq_len

    def __call__(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Apply rotary embedding.

        Args:
            x: [..., num_heads, head_dim]
            positions: [seq_len] integer positions

        Returns:
            x with first rotary_dim dims rotated, rest unchanged.
        """
        max_pos = int(positions.max()) + 1 if positions.size > 0 else 0
        if max_pos > self._max_cached:
            self._build_cache(max_pos * 2)

        cos = self.cos_cache[positions]  # [seq, rotary_dim/2]
        sin = self.sin_cache[positions]  # [seq, rotary_dim/2]

        # Reshape for broadcasting: [seq, 1, rotary_dim/2]
        cos = cos[:, np.newaxis, :]
        sin = sin[:, np.newaxis, :]

        x_rot = x[..., :self.rotary_dim]
        x_pass = x[..., self.rotary_dim:]

        # Split into even/odd pairs
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]

        # Apply rotation
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin

        # Interleave back
        rotated = np.empty_like(x_rot)
        rotated[..., 0::2] = o1
        rotated[..., 1::2] = o2

        return np.concatenate([rotated, x_pass], axis=-1)


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU / Swish activation: x * sigmoid(x)."""
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -88, 88))))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88, 88)))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20, x, np.log1p(np.exp(np.clip(x, -88, 20))))


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2 normalization along axis."""
    norm = np.sqrt(np.sum(x * x, axis=axis, keepdims=True) + eps)
    return x / norm


class Embedding:
    """Token embedding lookup table."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.weight = np.zeros((vocab_size, embed_dim), dtype=np.float32)

    def __call__(self, input_ids: np.ndarray) -> np.ndarray:
        """Lookup embeddings for token ids.

        Args:
            input_ids: [batch, seq_len] integer token ids

        Returns:
            [batch, seq_len, embed_dim] float32
        """
        return self.weight[input_ids]


class LinearLayer:
    """Dense linear projection (no bias by default, matching Qwen3.5)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.weight = np.zeros((out_features, in_features), dtype=np.float32)
        self.bias: Optional[np.ndarray] = (
            np.zeros(out_features, dtype=np.float32) if bias else None
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # x: [..., in_features] -> [..., out_features]
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class LMHead:
    """Language model output head (linear projection to vocab logits).

    Can optionally share weights with the embedding layer.
    """

    def __init__(self, hidden_size: int, vocab_size: int,
                 tied_weight: Optional[np.ndarray] = None) -> None:
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        if tied_weight is not None:
            self.weight = tied_weight
        else:
            self.weight = np.zeros((vocab_size, hidden_size), dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # x: [batch, seq_len, hidden_size] -> [batch, seq_len, vocab_size]
        return x @ self.weight.T


class DepthwiseConv1d:
    """Causal depthwise 1D convolution.

    Used in Gated DeltaNet for short-range context before the linear
    attention computation. kernel_size=4, groups=channels (depthwise).
    """

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        self.channels = channels
        self.kernel_size = kernel_size
        # Per-channel kernel: [channels, kernel_size]
        self.weight = np.zeros((channels, kernel_size), dtype=np.float32)
        self.bias = np.zeros(channels, dtype=np.float32)

    def __call__(self, x: np.ndarray, conv_state: Optional[np.ndarray] = None
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Apply causal depthwise conv1d.

        Args:
            x: [batch, seq_len, channels]
            conv_state: [batch, channels, kernel_size-1] from previous step,
                or None for fresh computation.

        Returns:
            (output, new_conv_state):
                output: [batch, seq_len, channels]
                new_conv_state: [batch, channels, kernel_size-1]
        """
        batch, seq_len, channels = x.shape
        k = self.kernel_size

        # Transpose to [batch, channels, seq_len] for conv
        xt = x.transpose(0, 2, 1)  # [B, C, S]

        if conv_state is not None:
            # Prepend previous state for causal padding
            xt_padded = np.concatenate([conv_state, xt], axis=2)  # [B, C, S+k-1]
        else:
            # Zero-pad left for causal convolution
            xt_padded = np.pad(xt, ((0, 0), (0, 0), (k - 1, 0)))

        # Depthwise convolution via sliding window
        out = np.zeros_like(xt)
        for i in range(k):
            out += xt_padded[:, :, i:i + seq_len] * self.weight[:, i:i + 1]
        out += self.bias[:, np.newaxis]

        # New conv state: last (k-1) timesteps
        new_state = xt_padded[:, :, -(k - 1):].copy()

        return out.transpose(0, 2, 1), new_state  # [B, S, C], [B, C, k-1]
