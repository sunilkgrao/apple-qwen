"""Hybrid KV cache and recurrent state management for Qwen3.5-35B-A3B.

The model has two types of layers with fundamentally different caching needs:
- Attention layers (10/40): standard KV cache storing past key/value pairs
- DeltaNet layers (30/40): compact recurrent state matrix [heads, dim, dim]

This hybrid approach is what enables 256K+ context on 128GB unified memory:
- KV cache for 10 attention layers at 256K context: ~10 * 2 * 2 * 256 * 256K * 2 bytes = ~5.2 GB
- Recurrent state for 30 DeltaNet layers: ~30 * 16 * 128 * 128 * 2 bytes = ~16 MB
  (thousands of times smaller than equivalent KV cache!)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ane_train.inference.engine import layer_type


class CacheLayer(ABC):
    """Base class for per-layer cache."""

    @abstractmethod
    def reset(self) -> None:
        """Clear cached state."""

    @abstractmethod
    def memory_bytes(self) -> int:
        """Return current memory usage in bytes."""


class KVCacheLayer(CacheLayer):
    """Standard KV cache for full attention layers.

    Stores past key and value tensors in contiguous memory.
    Uses paged allocation to avoid pre-allocating the full max_seq_len.
    """

    def __init__(
        self,
        layer_idx: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 256,
        dtype: np.dtype = np.float16,
    ) -> None:
        self.layer_idx = layer_idx
        self.max_seq_len = max_seq_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = dtype

        self._num_pages = math.ceil(max_seq_len / page_size)
        # Allocate pages lazily
        self._k_pages: list[np.ndarray | None] = [None] * self._num_pages
        self._v_pages: list[np.ndarray | None] = [None] * self._num_pages
        self._length: int = 0

    def _alloc_page(self, page_idx: int) -> None:
        """Allocate a single page of K and V cache."""
        shape = (self.page_size, self.num_kv_heads, self.head_dim)
        if self._k_pages[page_idx] is None:
            self._k_pages[page_idx] = np.zeros(shape, dtype=self.dtype)
            self._v_pages[page_idx] = np.zeros(shape, dtype=self.dtype)

    def update(self, k: np.ndarray, v: np.ndarray, start_pos: int) -> None:
        """Append new key and value tensors to the cache.

        Args:
            k: Keys of shape [seq_len, num_kv_heads, head_dim].
            v: Values of shape [seq_len, num_kv_heads, head_dim].
            start_pos: Starting position in the sequence.
        """
        seq_len = k.shape[0]
        for i in range(seq_len):
            pos = start_pos + i
            if pos >= self.max_seq_len:
                # Evict oldest page (sliding window)
                self._evict_oldest()
                pos = self.max_seq_len - 1

            page_idx = pos // self.page_size
            page_offset = pos % self.page_size
            self._alloc_page(page_idx)
            self._k_pages[page_idx][page_offset] = k[i]
            self._v_pages[page_idx][page_offset] = v[i]

        self._length = max(self._length, start_pos + seq_len)

    def get(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve cached K and V tensors up to the given length.

        Args:
            length: Number of tokens to retrieve.

        Returns:
            Tuple of (keys, values) each of shape [length, num_kv_heads, head_dim].
        """
        actual_len = min(length, self._length)
        k_out = np.zeros(
            (actual_len, self.num_kv_heads, self.head_dim), dtype=self.dtype
        )
        v_out = np.zeros(
            (actual_len, self.num_kv_heads, self.head_dim), dtype=self.dtype
        )

        for pos in range(actual_len):
            page_idx = pos // self.page_size
            page_offset = pos % self.page_size
            if self._k_pages[page_idx] is not None:
                k_out[pos] = self._k_pages[page_idx][page_offset]
                v_out[pos] = self._v_pages[page_idx][page_offset]

        return k_out, v_out

    def _evict_oldest(self) -> None:
        """Evict the oldest page and shift everything down.

        Implements sliding window: drops the first page_size tokens.
        """
        # Shift pages left
        self._k_pages.pop(0)
        self._v_pages.pop(0)
        # Add empty page at the end
        self._k_pages.append(None)
        self._v_pages.append(None)
        self._length -= self.page_size

    def reset(self) -> None:
        """Clear all cached data."""
        self._k_pages = [None] * self._num_pages
        self._v_pages = [None] * self._num_pages
        self._length = 0

    def memory_bytes(self) -> int:
        """Return current memory usage."""
        allocated_pages = sum(1 for p in self._k_pages if p is not None)
        bytes_per_page = self.page_size * self.num_kv_heads * self.head_dim * 2  # fp16
        return allocated_pages * bytes_per_page * 2  # K + V


class RecurrentStateLayer(CacheLayer):
    """Compact recurrent state for DeltaNet layers.

    Instead of storing O(n) past key-value pairs, DeltaNet maintains a
    fixed-size state matrix S of shape [num_heads, head_dim, head_dim].

    The state is updated recurrently:
        S_{t+1} = (1 - beta_t) * S_t + beta_t * outer(k_t, v_t)

    This means memory usage is O(1) regardless of context length --
    the key insight that enables 256K+ context on 128GB.
    """

    def __init__(
        self,
        layer_idx: int,
        num_qk_heads: int,
        head_dim: int,
        dtype: np.dtype = np.float32,
    ) -> None:
        self.layer_idx = layer_idx
        self.num_qk_heads = num_qk_heads
        self.head_dim = head_dim
        self.dtype = dtype

        # State matrix: [num_heads, head_dim, head_dim]
        self._state = np.zeros(
            (num_qk_heads, head_dim, head_dim), dtype=dtype
        )

    def get_state(self) -> np.ndarray:
        """Get the current recurrent state.

        Returns:
            State of shape [num_heads, head_dim, head_dim].
        """
        return self._state

    def set_state(self, state: np.ndarray) -> None:
        """Set the recurrent state after processing.

        Args:
            state: New state of shape [num_heads, head_dim, head_dim].
        """
        self._state = state.astype(self.dtype)

    def reset(self) -> None:
        """Reset state to zeros."""
        self._state[:] = 0

    def memory_bytes(self) -> int:
        """Return memory usage of the state matrix."""
        return self._state.nbytes

    # Convenience methods for update/query (used if not done inline in engine)

    def update(
        self, k: np.ndarray, v: np.ndarray, start_pos: int
    ) -> None:
        """No-op for compatibility. DeltaNet state is updated in the forward pass."""

    def get(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Not applicable for recurrent state. Returns empty arrays."""
        return np.array([]), np.array([])


class HybridCache:
    """Manages hybrid cache across all 40 layers.

    - 10 attention layers get KVCacheLayer (paged KV pairs)
    - 30 DeltaNet layers get RecurrentStateLayer (fixed-size state matrix)
    """

    def __init__(
        self,
        num_layers: int,
        max_seq_len: int,
        num_kv_heads: int,
        attn_head_dim: int,
        deltanet_v_heads: int,
        deltanet_qk_heads: int,
        deltanet_head_dim: int,
        page_size: int = 256,
        use_ane: bool = True,
    ) -> None:
        self.num_layers = num_layers
        self._layers: list[CacheLayer] = []

        for idx in range(num_layers):
            kind = layer_type(idx)
            if kind == "attention":
                self._layers.append(
                    KVCacheLayer(
                        layer_idx=idx,
                        max_seq_len=max_seq_len,
                        num_kv_heads=num_kv_heads,
                        head_dim=attn_head_dim,
                        page_size=page_size,
                    )
                )
            else:
                self._layers.append(
                    RecurrentStateLayer(
                        layer_idx=idx,
                        num_qk_heads=deltanet_qk_heads,
                        head_dim=deltanet_head_dim,
                    )
                )

    def get_layer(self, layer_idx: int) -> CacheLayer:
        """Get cache layer by index."""
        return self._layers[layer_idx]

    def reset(self) -> None:
        """Reset all layer caches."""
        for layer in self._layers:
            layer.reset()

    def total_memory_bytes(self) -> int:
        """Total memory used by all cache layers."""
        return sum(layer.memory_bytes() for layer in self._layers)

    def memory_breakdown(self) -> dict[str, int]:
        """Memory usage breakdown by cache type."""
        kv_bytes = sum(
            l.memory_bytes() for l in self._layers if isinstance(l, KVCacheLayer)
        )
        recurrent_bytes = sum(
            l.memory_bytes()
            for l in self._layers
            if isinstance(l, RecurrentStateLayer)
        )
        return {
            "kv_cache_bytes": kv_bytes,
            "recurrent_state_bytes": recurrent_bytes,
            "total_bytes": kv_bytes + recurrent_bytes,
            "kv_cache_layers": sum(
                1 for l in self._layers if isinstance(l, KVCacheLayer)
            ),
            "recurrent_state_layers": sum(
                1 for l in self._layers if isinstance(l, RecurrentStateLayer)
            ),
        }
