"""Full multi-head attention for Qwen3.5 (used in 10/40 layers).

Implements Grouped Query Attention (GQA) with:
- 16 query heads, 2 KV heads (8:1 GQA ratio)
- head_dim=256 with partial RoPE (rotary_dim=64)
- QK normalization via RMSNorm
- Output gating with sigmoid (attn_output_gate=True)
- No bias on projections

For ANE execution, the attention is decomposed into separate MIL kernels:
Q@K^T, masking, softmax, scores@V — matching the maderix/ANE pattern.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ane_train.model.config import Qwen35Config
from ane_train.model.layers import LinearLayer, RMSNorm, RotaryEmbedding, sigmoid


class KVCache:
    """Key-value cache for autoregressive full attention layers."""

    def __init__(self, batch_size: int, num_kv_heads: int, head_dim: int,
                 max_len: int = 8192) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_len = max_len
        self.key_cache = np.zeros((batch_size, num_kv_heads, max_len, head_dim),
                                  dtype=np.float32)
        self.value_cache = np.zeros((batch_size, num_kv_heads, max_len, head_dim),
                                    dtype=np.float32)
        self.seq_len = 0

    def update(self, key: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Append new KV and return the full cached KV.

        Args:
            key: [batch, num_kv_heads, new_len, head_dim]
            value: [batch, num_kv_heads, new_len, head_dim]

        Returns:
            (cached_key, cached_value) each [batch, num_kv_heads, total_len, head_dim]
        """
        new_len = key.shape[2]
        end = self.seq_len + new_len
        self.key_cache[:, :, self.seq_len:end, :] = key
        self.value_cache[:, :, self.seq_len:end, :] = value
        self.seq_len = end
        return self.key_cache[:, :, :end, :], self.value_cache[:, :, :end, :]


class FullAttention:
    """Grouped Query Attention with gated output for Qwen3.5.

    This is used in 1/4 of layers (every 4th layer). The full quadratic
    attention provides high-fidelity token interactions to complement
    the linear DeltaNet layers.

    Architecture:
        Q projection: hidden_size -> num_heads * head_dim * 2 (includes gate)
        K projection: hidden_size -> num_kv_heads * head_dim
        V projection: hidden_size -> num_kv_heads * head_dim
        O projection: num_heads * head_dim -> hidden_size
        Q/K are RMSNorm'd per head, then RoPE applied to first rotary_dim dims
        Output = O_proj(attn_output * sigmoid(gate))
    """

    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        self.config = config
        self.layer_idx = layer_idx

        self.num_heads = config.num_attention_heads       # 16
        self.num_kv_heads = config.num_key_value_heads    # 2
        self.head_dim = config.head_dim                   # 256
        self.num_kv_groups = self.num_heads // self.num_kv_heads  # 8
        self.scaling = self.head_dim ** -0.5
        self.rotary_dim = config.rotary_dim               # 64

        attn_dim = self.num_heads * self.head_dim         # 4096

        # Q proj outputs 2x for output gate
        self.q_proj = LinearLayer(config.hidden_size, attn_dim * 2, bias=False)
        self.k_proj = LinearLayer(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = LinearLayer(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = LinearLayer(attn_dim, config.hidden_size, bias=False)

        # Per-head RMSNorm for Q and K (before RoPE)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # RoPE
        self.rope = RotaryEmbedding(self.head_dim, self.rotary_dim, config.rope_theta)

        # Fused QKV projection weight (set by fuse_qkv_projections())
        self._fused_qkv_weight: Optional[np.ndarray] = None
        self._q_dim = attn_dim * 2  # includes gate
        self._kv_dim = self.num_kv_heads * self.head_dim

    def fuse_qkv_projections(self) -> None:
        """Fuse Q, K, V projections into a single matmul for decode.

        Stacks q_proj, k_proj, v_proj weights into one matrix.
        Replaces 3 matmuls with 1.
        """
        if self._fused_qkv_weight is not None:
            return
        self._fused_qkv_weight = np.concatenate([
            self.q_proj.weight,   # [q_dim, hidden]
            self.k_proj.weight,   # [kv_dim, hidden]
            self.v_proj.weight,   # [kv_dim, hidden]
        ], axis=0)  # [total, hidden]

    def __call__(self, hidden_states: np.ndarray, positions: np.ndarray,
                 attention_mask: Optional[np.ndarray] = None,
                 kv_cache: Optional[KVCache] = None
                 ) -> tuple[np.ndarray, Optional[KVCache]]:
        """Forward pass.

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            positions: [seq_len] integer position indices
            attention_mask: [batch, 1, seq_len, total_len] additive mask
                (0 for attend, -inf for mask)
            kv_cache: Optional KV cache for autoregressive generation.

        Returns:
            (output, kv_cache):
                output: [batch, seq_len, hidden_size]
                kv_cache: Updated cache (same object if passed in)
        """
        batch, seq_len, _ = hidden_states.shape

        # Project Q (with gate), K, V
        if self._fused_qkv_weight is not None:
            # Fused: single matmul, then slice (3 matmuls -> 1)
            fused = hidden_states @ self._fused_qkv_weight.T
            qg = fused[..., :self._q_dim]
            d1 = self._q_dim + self._kv_dim
            k = fused[..., self._q_dim:d1]
            v = fused[..., d1:]
        else:
            qg = self.q_proj(hidden_states)  # [B, S, num_heads * head_dim * 2]
            k = self.k_proj(hidden_states)  # [B, S, num_kv_heads * head_dim]
            v = self.v_proj(hidden_states)  # [B, S, num_kv_heads * head_dim]

        # Split Q and gate: HF interleaves per head [q0|gate0|q1|gate1|...]
        # Reshape to [B, S, num_heads, head_dim*2], split on last dim
        qg = qg.reshape(batch, seq_len, self.num_heads, self.head_dim * 2)
        q = qg[..., :self.head_dim]      # [B, S, num_heads, head_dim]
        gate = qg[..., self.head_dim:]    # [B, S, num_heads, head_dim]
        gate = gate.reshape(batch, seq_len, -1)  # [B, S, num_heads * head_dim]

        k = k.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.reshape(batch, seq_len, self.num_kv_heads, self.head_dim)

        # Per-head QK normalization
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE (only to first rotary_dim dimensions)
        q = self.rope(q, positions)
        k = self.rope(k, positions)

        # Transpose to [batch, heads, seq, dim]
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        # Update KV cache
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        # GQA: expand K,V heads to match Q heads
        if self.num_kv_groups > 1:
            k = np.repeat(k, self.num_kv_groups, axis=1)  # [B, num_heads, total_len, dim]
            v = np.repeat(v, self.num_kv_groups, axis=1)

        # Scaled dot-product attention
        total_len = k.shape[2]
        attn_weights = np.matmul(q, k.transpose(0, 1, 3, 2)) * self.scaling
        # [B, num_heads, seq_len, total_len]

        # Causal mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        elif kv_cache is None:
            # Auto causal mask for prefill
            causal = np.triu(np.full((seq_len, total_len), -1e9, dtype=np.float32), k=1)
            attn_weights = attn_weights + causal[np.newaxis, np.newaxis, :, :]

        # Softmax
        attn_weights = attn_weights - np.max(attn_weights, axis=-1, keepdims=True)
        attn_weights = np.exp(attn_weights)
        attn_weights = attn_weights / (np.sum(attn_weights, axis=-1, keepdims=True) + 1e-9)

        # Attend
        attn_output = np.matmul(attn_weights, v)  # [B, num_heads, seq_len, head_dim]

        # Transpose back to [B, seq_len, num_heads, head_dim] and flatten
        attn_output = attn_output.transpose(0, 2, 1, 3)
        attn_output = attn_output.reshape(batch, seq_len, -1)  # [B, S, num_heads*head_dim]

        # Output gating: output * sigmoid(gate)
        attn_output = attn_output * sigmoid(gate)
        output = self.o_proj(attn_output)

        return output, kv_cache

    def get_mil_ops(self) -> list[dict]:
        """Return MIL operation descriptors for ANE compilation.

        Attention is decomposed into separate kernels matching the
        maderix/ANE pattern: Q@K^T, mask+softmax, scores@V.
        """
        h = self.config.hidden_size
        attn_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        return [
            # Q projection (includes gate) as 1x1 conv
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_attn_q",
                "in_channels": h,
                "out_channels": attn_dim * 2,
                "kernel": (1, 1),
                "weights_shape": (attn_dim * 2, h, 1, 1),
            },
            # K projection
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_attn_k",
                "in_channels": h,
                "out_channels": kv_dim,
                "kernel": (1, 1),
                "weights_shape": (kv_dim, h, 1, 1),
            },
            # V projection
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_attn_v",
                "in_channels": h,
                "out_channels": kv_dim,
                "kernel": (1, 1),
                "weights_shape": (kv_dim, h, 1, 1),
            },
            # Q @ K^T matmul
            {
                "op": "matmul",
                "name": f"layer{self.layer_idx}_attn_qk",
                "note": "Q@K^T with GQA expansion, per-head",
            },
            # Causal mask + softmax (fused)
            {
                "op": "softmax",
                "name": f"layer{self.layer_idx}_attn_softmax",
                "note": "Additive causal mask then softmax on last dim",
            },
            # Scores @ V matmul
            {
                "op": "matmul",
                "name": f"layer{self.layer_idx}_attn_sv",
                "note": "attn_weights @ V",
            },
            # Output projection
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_attn_out",
                "in_channels": attn_dim,
                "out_channels": h,
                "kernel": (1, 1),
                "weights_shape": (h, attn_dim, 1, 1),
            },
        ]
