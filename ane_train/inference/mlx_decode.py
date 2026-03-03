"""MLX decode backend for Qwen3.5-35B-A3B.

Targets 100+ tok/s on M3 Max via:
- MLX lazy evaluation (batches ops into single GPU submission)
- int4 quantization (3x memory bandwidth savings)
- mx.compile for full forward pass graph fusion
- Stacked expert weights with fancy-indexed batched matmul

Architecture mirrors the numpy model exactly:
- 30 GatedDeltaNet layers + 10 full attention layers
- 256 MoE experts (top-8 routing) + shared expert per layer
- Partial RoPE, GQA, output gating, additive norm parameterization
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ane_train.model.config import Qwen35Config


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _softplus(x: mx.array) -> mx.array:
    return mx.where(x > 20, x, mx.log1p(mx.exp(mx.clip(x, -88, 20))))


def _l2_normalize(x: mx.array, axis: int = -1) -> mx.array:
    norm = mx.sqrt(mx.sum(x * x, axis=axis, keepdims=True) + 1e-12)
    return x / norm


# ---------------------------------------------------------------------------
# Model modules
# ---------------------------------------------------------------------------

class MLXRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class MLXRotaryEmbedding(nn.Module):
    """RoPE using mx.fast.rope for single fused kernel."""

    def __init__(self, head_dim: int, rotary_dim: int,
                 theta: float = 10_000_000.0, max_seq_len: int = 8192):
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.theta = theta

    def __call__(self, x: mx.array, positions: mx.array) -> mx.array:
        # mx.fast.rope applies RoPE in a single fused kernel
        # x: [..., heads, head_dim], offset = position for decode
        return mx.fast.rope(
            x, self.rotary_dim,
            traditional=True,
            base=self.theta,
            scale=1.0,
            offset=positions[0],
        )


def _make_deltanet_metal_kernel(num_k_heads, num_v_heads, head_k_dim, head_v_dim):
    """Create a fused Metal kernel for the DeltaNet recurrent step.

    Fuses ~15 separate GPU operations (GQA expansion, L2 normalization,
    state decay, retrieve, delta update, state write, output read) into
    a single Metal kernel dispatch. Each GPU thread handles one element
    of one value head's output.
    """
    groups = num_v_heads // num_k_heads
    header = f"""
#define NUM_K_HEADS {num_k_heads}
#define NUM_V_HEADS {num_v_heads}
#define HEAD_K_DIM {head_k_dim}
#define HEAD_V_DIM {head_v_dim}
#define GROUPS {groups}
#define Q_SCALE {1.0 / math.sqrt(head_k_dim)}f
"""
    source = """
    uint head_idx = thread_position_in_grid.x / HEAD_V_DIM;
    uint v_idx = thread_position_in_grid.x % HEAD_V_DIM;
    uint k_head = head_idx / GROUPS;
    if (head_idx >= NUM_V_HEADS) return;
    uint state_base = head_idx * HEAD_K_DIM * HEAD_V_DIM;
    uint q_base = k_head * HEAD_K_DIM;
    uint k_base = k_head * HEAD_K_DIM;
    uint v_base = head_idx * HEAD_V_DIM;
    float k_sq_sum = 0.0f;
    for (uint i = 0; i < HEAD_K_DIM; i++) { float kv = (float)k_in[k_base + i]; k_sq_sum += kv * kv; }
    float k_inv_norm = rsqrt(k_sq_sum + 1e-12f);
    float q_sq_sum = 0.0f;
    for (uint i = 0; i < HEAD_K_DIM; i++) { float qv = (float)q_in[q_base + i]; q_sq_sum += qv * qv; }
    float q_inv_norm = rsqrt(q_sq_sum + 1e-12f) * Q_SCALE;
    float alpha = exp((float)alpha_log[head_idx]);
    float beta_val = (float)beta_in[head_idx];
    float v_val = (float)v_in[v_base + v_idx];
    float v_hat = 0.0f;
    for (uint ki = 0; ki < HEAD_K_DIM; ki++) {
        float s = (float)state_in[state_base + ki * HEAD_V_DIM + v_idx] * alpha;
        float k_n = (float)k_in[k_base + ki] * k_inv_norm;
        v_hat += s * k_n;
        state_out[state_base + ki * HEAD_V_DIM + v_idx] = (T)s;
    }
    float delta = (v_val - v_hat) * beta_val;
    float output_val = 0.0f;
    for (uint ki = 0; ki < HEAD_K_DIM; ki++) {
        float s = (float)state_out[state_base + ki * HEAD_V_DIM + v_idx];
        float k_n = (float)k_in[k_base + ki] * k_inv_norm;
        s += k_n * delta;
        state_out[state_base + ki * HEAD_V_DIM + v_idx] = (T)s;
        float q_n = (float)q_in[q_base + ki] * q_inv_norm;
        output_val += s * q_n;
    }
    out[head_idx * HEAD_V_DIM + v_idx] = (T)output_val;
"""
    return mx.fast.metal_kernel(
        name="deltanet_recurrent",
        input_names=["q_in", "k_in", "v_in", "alpha_log", "beta_in", "state_in"],
        output_names=["out", "state_out"],
        source=source,
        header=header,
    )

# Module-level cache for the metal kernel (created once, shared across layers)
_deltanet_kernel_cache: dict = {}


class MLXDeltaNet(nn.Module):
    """Gated DeltaNet linear attention layer."""

    def __init__(self, config: Qwen35Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx

        self.num_k_heads = config.linear_num_key_heads      # 16
        self.num_v_heads = config.linear_num_value_heads     # 32
        self.head_k_dim = config.linear_key_head_dim         # 128
        self.head_v_dim = config.linear_value_head_dim       # 128
        self.groups = self.num_v_heads // self.num_k_heads   # 2
        self._total_threads = self.num_v_heads * self.head_v_dim  # 4096

        key_dim = self.num_k_heads * self.head_k_dim         # 2048
        value_dim = self.num_v_heads * self.head_v_dim       # 4096
        qkv_dim = key_dim * 2 + value_dim                   # 8192
        self._qkv_dim = qkv_dim
        self._z_dim = value_dim
        self._a_dim = self.num_v_heads
        self._b_dim = self.num_v_heads

        # Fused input projection: QKV + Z + A + B
        total_out = qkv_dim + value_dim + self.num_v_heads * 2
        self.fused_proj = nn.Linear(config.hidden_size, total_out, bias=False)

        # Depthwise conv1d (causal, kernel=4)
        self.conv_weight = mx.zeros((qkv_dim, config.linear_conv_kernel_dim))
        self.conv_bias = mx.zeros((qkv_dim,))
        self.conv_kernel_size = config.linear_conv_kernel_dim

        # Delta rule parameters
        self.A_log = mx.array(np.ones(self.num_v_heads, dtype=np.float32) * 0.5)
        self.dt_bias = mx.zeros((self.num_v_heads,))

        # Output
        self.norm = MLXRMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(value_dim, config.hidden_size, bias=False)

    def _conv1d_step(self, x: mx.array, conv_state: mx.array) -> tuple[mx.array, mx.array]:
        """Single-step causal depthwise conv1d.

        Args:
            x: [B, 1, C]
            conv_state: [B, C, K-1]

        Returns:
            output: [B, 1, C]
            new_conv_state: [B, C, K-1]
        """
        xt = mx.transpose(x, axes=(0, 2, 1))  # [B, C, 1]
        new_state = mx.concatenate([conv_state, xt], axis=2)  # [B, C, K]

        # Depthwise conv: sum over kernel
        out = mx.sum(new_state * self.conv_weight, axis=2) + self.conv_bias  # [B, C]

        # Slide: keep last K-1
        updated_state = new_state[:, :, 1:]
        return out[:, None, :], updated_state  # [B, 1, C], [B, C, K-1]

    def _conv1d_prefill(self, x: mx.array, conv_state: Optional[mx.array]
                        ) -> tuple[mx.array, mx.array]:
        """Multi-step causal depthwise conv1d.

        Args:
            x: [B, S, C]
            conv_state: [B, C, K-1] or None

        Returns:
            output: [B, S, C]
            new_conv_state: [B, C, K-1]
        """
        B, S, C = x.shape
        k = self.conv_kernel_size
        xt = mx.transpose(x, axes=(0, 2, 1))  # [B, C, S]

        if conv_state is not None:
            xt_padded = mx.concatenate([conv_state, xt], axis=2)
        else:
            xt_padded = mx.pad(xt, ((0, 0), (0, 0), (k - 1, 0)))

        # Sliding window conv
        out = mx.zeros_like(xt)
        for i in range(k):
            out = out + xt_padded[:, :, i:i + S] * self.conv_weight[:, i:i + 1]
        out = out + self.conv_bias[:, None]

        new_state = xt_padded[:, :, -(k - 1):]
        return mx.transpose(out, axes=(0, 2, 1)), new_state

    def _get_metal_kernel(self):
        """Get or create the fused Metal kernel for this layer's dimensions."""
        key = (self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim)
        if key not in _deltanet_kernel_cache:
            _deltanet_kernel_cache[key] = _make_deltanet_metal_kernel(*key)
        return _deltanet_kernel_cache[key]

    def _recurrent_step(self, q, k, v, alpha_log, beta, state):
        """Single recurrent delta rule step using fused Metal kernel.

        Args:
            q: [B, num_k_heads, head_k_dim]
            k: [B, num_k_heads, head_k_dim]
            v: [B, num_v_heads, head_v_dim]
            alpha_log: [B, num_v_heads]
            beta: [B, num_v_heads]
            state: [B, num_v_heads, head_k_dim, head_v_dim]

        Returns:
            output: [B, num_v_heads, head_v_dim]
            new_state: [B, num_v_heads, head_k_dim, head_v_dim]
        """
        kernel = self._get_metal_kernel()
        # Metal kernel operates on batch=0 (decode is always B=1)
        outputs = kernel(
            inputs=[
                q[0].astype(mx.float32),
                k[0].astype(mx.float32),
                v[0].astype(mx.float32),
                alpha_log[0].astype(mx.float32),
                beta[0].astype(mx.float32),
                state[0].astype(mx.float32),
            ],
            template=[("T", mx.float32)],
            grid=(self._total_threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (self.num_v_heads, self.head_v_dim),
                (self.num_v_heads, self.head_k_dim, self.head_v_dim),
            ],
            output_dtypes=[mx.float32, mx.float32],
        )
        # Add batch dim back
        return outputs[0][None, :, :], outputs[1][None, :, :, :]

    def __call__(self, hidden_states: mx.array,
                 recurrent_state: mx.array,
                 conv_state: mx.array,
                 ) -> tuple[mx.array, mx.array, mx.array]:
        """Forward pass.

        Args:
            hidden_states: [B, S, hidden]
            recurrent_state: [B, num_v_heads, head_k_dim, head_v_dim]
            conv_state: [B, C, K-1]

        Returns:
            (output, new_recurrent_state, new_conv_state)
        """
        B, S, _ = hidden_states.shape

        # Fused projection
        fused = self.fused_proj(hidden_states)  # [B, S, total]
        d0 = self._qkv_dim
        d1 = d0 + self._z_dim
        d2 = d1 + self._a_dim

        qkv_raw = fused[..., :d0]
        z_raw = fused[..., d0:d1]
        a_raw = fused[..., d1:d2]
        b_raw = fused[..., d2:]

        # Conv on QKV only
        if S == 1:
            qkv, new_conv = self._conv1d_step(qkv_raw, conv_state)
        else:
            qkv, new_conv = self._conv1d_prefill(qkv_raw, conv_state)
        qkv = _silu(qkv)

        # Z: reshape for gating
        z = z_raw.reshape(B, S, self.num_v_heads, self.head_v_dim)

        # Split QKV
        key_dim = self.num_k_heads * self.head_k_dim
        value_dim = self.num_v_heads * self.head_v_dim

        q = qkv[..., :key_dim].reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = qkv[..., key_dim:2 * key_dim].reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = qkv[..., 2 * key_dim:].reshape(B, S, self.num_v_heads, self.head_v_dim)

        # Gates
        beta = mx.sigmoid(b_raw)  # [B, S, num_v_heads]
        alpha_log = -mx.exp(self.A_log) * _softplus(a_raw + self.dt_bias)

        # Recurrent processing — optimized for S=1 (decode)
        if S == 1:
            out_t, recurrent_state = self._recurrent_step(
                q[:, 0], k[:, 0], v[:, 0],
                alpha_log[:, 0], beta[:, 0],
                recurrent_state,
            )
            context = out_t[:, None, :, :]  # [B, 1, num_v_heads, head_v_dim]
        else:
            outputs = []
            for t in range(S):
                out_t, recurrent_state = self._recurrent_step(
                    q[:, t], k[:, t], v[:, t],
                    alpha_log[:, t], beta[:, t],
                    recurrent_state,
                )
                outputs.append(out_t)
            context = mx.stack(outputs, axis=1)

        # Gated RMSNorm output
        context = self.norm(context)
        context = context * _silu(z)

        # Flatten and project
        context = context.reshape(B, S, -1)
        output = self.out_proj(context)

        return output, recurrent_state, new_conv


class MLXAttention(nn.Module):
    """Grouped Query Attention with gated output."""

    def __init__(self, config: Qwen35Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx

        self.num_heads = config.num_attention_heads        # 16
        self.num_kv_heads = config.num_key_value_heads     # 2
        self.head_dim = config.head_dim                    # 256
        self.num_kv_groups = self.num_heads // self.num_kv_heads  # 8
        self.scaling = self.head_dim ** -0.5
        self.rotary_dim = config.rotary_dim                # 64

        attn_dim = self.num_heads * self.head_dim          # 4096
        kv_dim = self.num_kv_heads * self.head_dim         # 512

        # Fused QKV: Q(+gate) + K + V
        self._q_dim = attn_dim * 2  # includes gate
        self._kv_dim = kv_dim
        total_qkv = self._q_dim + kv_dim * 2
        self.fused_qkv = nn.Linear(config.hidden_size, total_qkv, bias=False)

        self.o_proj = nn.Linear(attn_dim, config.hidden_size, bias=False)

        # Per-head QK norms
        self.q_norm = MLXRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = MLXRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # RoPE
        self.rope = MLXRotaryEmbedding(self.head_dim, self.rotary_dim, config.rope_theta)

        # Fixed-cache mode for compiled decode
        self.use_fixed_cache = False
        self._cache_indices = mx.arange(8192)  # pre-allocated position indices

    def __call__(self, hidden_states: mx.array, positions: mx.array,
                 kv_cache_k: mx.array,
                 kv_cache_v: mx.array,
                 ) -> tuple[mx.array, mx.array, mx.array]:
        """Forward pass supporting both variable and fixed-size KV caches.

        Variable mode (use_fixed_cache=False): concat-based, for prefill.
        Fixed mode (use_fixed_cache=True): pre-allocated cache with mx.where
        writes, constant shapes for mx.compile.
        """
        B, S, _ = hidden_states.shape

        # Fused QKV projection
        fused = self.fused_qkv(hidden_states)
        qg = fused[..., :self._q_dim]
        d1 = self._q_dim + self._kv_dim
        k = fused[..., self._q_dim:d1]
        v = fused[..., d1:]

        # Split Q and gate
        qg = qg.reshape(B, S, self.num_heads, self.head_dim * 2)
        q = qg[..., :self.head_dim]     # [B, S, num_heads, head_dim]
        gate = qg[..., self.head_dim:]  # [B, S, num_heads, head_dim]
        gate = gate.reshape(B, S, -1)   # [B, S, attn_dim]

        k = k.reshape(B, S, self.num_kv_heads, self.head_dim)
        v = v.reshape(B, S, self.num_kv_heads, self.head_dim)

        # Per-head QK norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE
        q = self.rope(q, positions)
        k = self.rope(k, positions)

        # Transpose to [B, heads, S, dim]
        q = mx.transpose(q, axes=(0, 2, 1, 3))
        k = mx.transpose(k, axes=(0, 2, 1, 3))
        v = mx.transpose(v, axes=(0, 2, 1, 3))

        if self.use_fixed_cache:
            # Fixed-size cache: write new K/V at position, shapes stay constant
            pos = positions[0]  # scalar
            indices = self._cache_indices  # [max_len], pre-allocated
            write_mask = (indices == pos)[None, None, :, None]  # [1,1,max_len,1]

            # Write new K/V into cache at position
            kv_cache_k = mx.where(write_mask, k, kv_cache_k)
            kv_cache_v = mx.where(write_mask, v, kv_cache_v)

            new_cache_k = kv_cache_k
            new_cache_v = kv_cache_v

            # GQA: expand KV heads via reshape + broadcast (no copy)
            # [B, kv_heads, L, dim] -> [B, kv_heads, 1, L, dim] -> [B, kv_heads, groups, L, dim]
            k_full = mx.broadcast_to(
                kv_cache_k[:, :, None, :, :],
                (B, self.num_kv_heads, self.num_kv_groups, kv_cache_k.shape[2], self.head_dim),
            ).reshape(B, self.num_heads, kv_cache_k.shape[2], self.head_dim)
            v_full = mx.broadcast_to(
                kv_cache_v[:, :, None, :, :],
                (B, self.num_kv_heads, self.num_kv_groups, kv_cache_v.shape[2], self.head_dim),
            ).reshape(B, self.num_heads, kv_cache_v.shape[2], self.head_dim)

            # Manual attention: Q @ K^T * scale
            attn_weights = (q @ mx.transpose(k_full, axes=(0, 1, 3, 2))) * self.scaling

            # Causal mask: only attend to positions <= current
            causal_mask = mx.where(
                (indices > pos)[None, None, None, :],
                mx.array(-1e9),
                mx.array(0.0),
            )
            attn_weights = attn_weights + causal_mask

            # Stable softmax
            attn_weights = attn_weights - mx.max(attn_weights, axis=-1, keepdims=True)
            attn_weights = mx.exp(attn_weights)
            attn_weights = attn_weights / (mx.sum(attn_weights, axis=-1, keepdims=True) + 1e-9)

            attn_output = attn_weights @ v_full
        else:
            # Variable-size cache: concatenate (for prefill, not compiled)
            k = mx.concatenate([kv_cache_k, k], axis=2)
            v = mx.concatenate([kv_cache_v, v], axis=2)

            new_cache_k = k
            new_cache_v = v

            # GQA expand for prefill
            k_full = mx.broadcast_to(
                k[:, :, None, :, :],
                (B, self.num_kv_heads, self.num_kv_groups, k.shape[2], self.head_dim),
            ).reshape(B, self.num_heads, k.shape[2], self.head_dim)
            v_full = mx.broadcast_to(
                v[:, :, None, :, :],
                (B, self.num_kv_heads, self.num_kv_groups, v.shape[2], self.head_dim),
            ).reshape(B, self.num_heads, v.shape[2], self.head_dim)

            # Manual attention
            total_len = k.shape[2]
            attn_weights = (q @ mx.transpose(k_full, axes=(0, 1, 3, 2))) * self.scaling

            if S > 1:
                causal = mx.triu(mx.full((S, total_len), -1e9), k=total_len - S + 1)
                attn_weights = attn_weights + causal[None, None, :, :]

            attn_weights = attn_weights - mx.max(attn_weights, axis=-1, keepdims=True)
            attn_weights = mx.exp(attn_weights)
            attn_weights = attn_weights / (mx.sum(attn_weights, axis=-1, keepdims=True) + 1e-9)

            attn_output = attn_weights @ v_full

        # Transpose and flatten
        attn_output = mx.transpose(attn_output, axes=(0, 2, 1, 3))
        attn_output = attn_output.reshape(B, S, -1)

        # Output gating
        attn_output = attn_output * mx.sigmoid(gate)
        output = self.o_proj(attn_output)

        return output, new_cache_k, new_cache_v


class MLXMoE(nn.Module):
    """Mixture of Experts: router + stacked experts + shared expert."""

    def __init__(self, config: Qwen35Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.intermediate_size = config.moe_intermediate_size
        self.hidden_size = config.hidden_size

        # Router (kept in fp32 for accuracy)
        self.router_weight = mx.zeros((config.num_experts, config.hidden_size))

        # Stacked expert weights: fancy-index for batched decode
        self.gate_up_stacked = mx.zeros(
            (config.num_experts, config.moe_intermediate_size * 2, config.hidden_size)
        )
        self.down_stacked = mx.zeros(
            (config.num_experts, config.hidden_size, config.moe_intermediate_size)
        )

        # Shared expert
        self.shared_gate_up = nn.Linear(
            config.hidden_size, config.shared_expert_intermediate_size * 2, bias=False
        )
        self.shared_down = nn.Linear(
            config.shared_expert_intermediate_size, config.hidden_size, bias=False
        )
        self.shared_gate = nn.Linear(config.hidden_size, 1, bias=False)

        # Quantized expert storage (set by quantize_experts)
        self._experts_quantized = False
        self._quant_group_size = 64
        self._quant_bits = 4

    def quantize_experts(self, bits: int = 4, group_size: int = 64):
        """Quantize stacked expert weights to int4/int8.

        Reshapes 3D [E, out, in] to 2D for quantization, then reshapes back
        so fancy-indexing works on the first (expert) dimension.
        """
        self._quant_bits = bits
        self._quant_group_size = group_size

        # gate_up_stacked: [E, inter*2, hidden]
        E, out_f, in_f = self.gate_up_stacked.shape
        gu_2d = self.gate_up_stacked.reshape(E * out_f, in_f)
        q, s, b = mx.quantize(gu_2d, group_size=group_size, bits=bits)
        self.gate_up_q = q.reshape(E, out_f, -1)
        self.gate_up_scales = s.reshape(E, out_f, -1)
        self.gate_up_biases = b.reshape(E, out_f, -1)

        # down_stacked: [E, hidden, inter]
        E, out_f, in_f = self.down_stacked.shape
        d_2d = self.down_stacked.reshape(E * out_f, in_f)
        q, s, b = mx.quantize(d_2d, group_size=group_size, bits=bits)
        self.down_q = q.reshape(E, out_f, -1)
        self.down_scales = s.reshape(E, out_f, -1)
        self.down_biases = b.reshape(E, out_f, -1)

        # Free full-precision stacked weights
        self.gate_up_stacked = mx.zeros((1,))
        self.down_stacked = mx.zeros((1,))
        self._experts_quantized = True

    def _shared_expert(self, x: mx.array) -> mx.array:
        gate_val = mx.sigmoid(self.shared_gate(x))
        gu = self.shared_gate_up(x)
        inter = self.intermediate_size
        gate = gu[..., :inter]
        up = gu[..., inter:]
        return gate_val * self.shared_down(_silu(gate) * up)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        """Forward pass.

        Args:
            hidden_states: [B, S, hidden]

        Returns:
            output: [B, S, hidden]
        """
        B, S, H = hidden_states.shape
        flat = hidden_states.reshape(-1, H)  # [T, H]

        # Router: logits -> softmax -> top-k
        logits = flat @ self.router_weight.T  # [T, num_experts]
        probs = mx.softmax(logits, axis=-1)

        # Top-k selection
        top_indices = mx.argpartition(-probs, kth=self.num_experts_per_tok, axis=-1)
        top_indices = top_indices[:, :self.num_experts_per_tok]  # [T, 8]
        top_weights = mx.take_along_axis(probs, top_indices, axis=-1)

        # Normalize top-k weights
        top_weights = top_weights / (mx.sum(top_weights, axis=-1, keepdims=True) + 1e-9)

        # For decode (T=1): vectorized single-token expert computation
        inter = self.intermediate_size
        active_ids = top_indices[0]      # [8]
        active_wts = top_weights[0]      # [8]
        x_vec = flat[0]                  # [H]

        if self._experts_quantized:
            # Fused quantized matmul: 3.4x faster than dequantize + matmul
            # gate_up: x @ W^T using quantized_matmul
            # x_vec [H] -> [1, H], result [1, 8, inter*2] or [8, inter*2]
            gu_q = self.gate_up_q[active_ids]       # [8, inter*2, packed]
            gu_s = self.gate_up_scales[active_ids]   # [8, inter*2, groups]
            gu_b = self.gate_up_biases[active_ids]   # [8, inter*2, groups]
            gate_up = mx.quantized_matmul(
                x_vec[None, :], gu_q, gu_s, gu_b,
                transpose=True, group_size=self._quant_group_size,
                bits=self._quant_bits,
            )  # [1, 8, inter*2] or [8, inter*2]
            if gate_up.ndim == 3:
                gate_up = gate_up.squeeze(axis=0)  # [8, inter*2]
        else:
            w_gu = self.gate_up_stacked[active_ids]     # [8, inter*2, H]
            gate_up = w_gu @ x_vec  # [8, inter*2]

        gate = gate_up[:, :inter]
        up = gate_up[:, inter:]
        activated = _silu(gate) * up                  # [8, inter]

        if self._experts_quantized:
            dn_q = self.down_q[active_ids]
            dn_s = self.down_scales[active_ids]
            dn_b = self.down_biases[active_ids]
            expert_outs = mx.quantized_matmul(
                activated[:, None, :], dn_q, dn_s, dn_b,
                transpose=True, group_size=self._quant_group_size,
                bits=self._quant_bits,
            )  # [8, 1, H]
            if expert_outs.ndim == 3:
                expert_outs = expert_outs.squeeze(axis=1)  # [8, H]
        else:
            w_down = self.down_stacked[active_ids]       # [8, H, inter]
            expert_outs = (w_down @ activated[:, :, None]).squeeze(axis=-1)

        # Weighted sum: [1, 8] @ [8, H] -> [1, H] -> [H]
        routed = (active_wts[None, :] @ expert_outs).squeeze(axis=0)

        # Shared expert
        shared_out = self._shared_expert(flat)
        output = (routed[None, :] + shared_out)  # [1, H]

        return output.reshape(B, S, H)


class MLXDecoderLayer(nn.Module):
    """Single decoder layer: norm -> mixer -> residual -> norm -> MoE -> residual."""

    def __init__(self, config: Qwen35Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]

        self.input_norm = MLXRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_norm = MLXRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if self.layer_type == "linear_attention":
            self.delta_net = MLXDeltaNet(config, layer_idx)
            self.attention = None
        else:
            self.attention = MLXAttention(config, layer_idx)
            self.delta_net = None

        self.moe = MLXMoE(config, layer_idx)


class MLXQwen35(nn.Module):
    """Full Qwen3.5-35B-A3B model in MLX."""

    def __init__(self, config: Qwen35Config):
        super().__init__()
        self.config = config

        self.embed_weight = mx.zeros((config.vocab_size, config.hidden_size))
        self.layers = [MLXDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.final_norm = MLXRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head_weight = mx.zeros((config.vocab_size, config.hidden_size))

    def __call__(
        self,
        token: mx.array,
        positions: mx.array,
        delta_states: list[tuple[mx.array, mx.array]],
        kv_caches: list[tuple[mx.array, mx.array]],
    ) -> tuple[mx.array, list, list]:
        """Forward pass (single token or short sequence).

        Args:
            token: [B, S] int token ids
            positions: [S] int positions
            delta_states: per-layer (recurrent_state, conv_state) or None
            kv_caches: per-layer (k_cache, v_cache) or None

        Returns:
            (logits, new_delta_states, new_kv_caches)
        """
        # Embedding lookup (dequantize if quantized)
        if getattr(self, '_embed_quantized', False):
            hidden = mx.dequantize(
                self.embed_q[token],
                self.embed_scales[token],
                self.embed_biases[token],
                group_size=self._embed_group_size,
                bits=self._embed_bits,
            )
        else:
            hidden = self.embed_weight[token]  # [B, S, hidden]

        new_delta_states = []
        new_kv_caches = []

        for i, layer in enumerate(self.layers):
            # Pre-norm
            normed = layer.input_norm(hidden)

            if layer.layer_type == "linear_attention":
                rec_state, conv_st = delta_states[i]
                mixer_out, new_rec, new_conv = layer.delta_net(
                    normed, rec_state, conv_st
                )
                new_delta_states.append((new_rec, new_conv))
                new_kv_caches.append(kv_caches[i])  # pass through
            else:
                cache_k, cache_v = kv_caches[i]
                mixer_out, new_k, new_v = layer.attention(
                    normed, positions, cache_k, cache_v
                )
                new_delta_states.append(delta_states[i])  # pass through
                new_kv_caches.append((new_k, new_v))

            hidden = hidden + mixer_out

            # Post-norm + MoE
            normed = layer.post_attn_norm(hidden)
            moe_out = layer.moe(normed)
            hidden = hidden + moe_out

        hidden = self.final_norm(hidden)

        # LM head (quantized matmul if available)
        if getattr(self, '_lm_head_quantized', False):
            logits = mx.quantized_matmul(
                hidden, self.lm_head_q, self.lm_head_scales, self.lm_head_biases,
                transpose=True,
                group_size=self._lm_head_group_size, bits=self._lm_head_bits,
            )
        else:
            logits = hidden @ self.lm_head_weight.T  # [B, S, vocab]

        return logits, new_delta_states, new_kv_caches


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_mlx_weights(model_dir: str, config: Qwen35Config) -> MLXQwen35:
    """Load safetensors weights into an MLXQwen35 model.

    Uses mx.load for native safetensors → MLX loading (lazy, zero-copy on
    Apple Silicon unified memory). Applies:
    - Additive norm parameterization (1 + weight)
    - Conv1d weight squeeze [C, 1, K] -> [C, K]
    - Fused projection stacking (QKV+Z+A+B for DeltaNet, Q+K+V for attention)
    - Pre-stacked expert tensors kept as-is
    """
    import re
    model_dir = Path(model_dir)
    model = MLXQwen35(config)

    shard_files = sorted(model_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files in {model_dir}")

    # Collect DeltaNet/Attention projections per layer for fusing
    layer_dn_projs: dict[int, dict[str, mx.array]] = {}
    layer_attn_projs: dict[int, dict[str, mx.array]] = {}

    loaded = 0
    for shard_idx, shard_path in enumerate(shard_files):
        print(f"Loading shard {shard_idx + 1}/{len(shard_files)}: {shard_path.name}")
        weights = mx.load(str(shard_path))

        for hf_name, tensor in weights.items():
            # Strip prefix
            name = hf_name
            if name.startswith("model.language_model."):
                name = name[len("model.language_model."):]
            elif name.startswith("model."):
                name = name[len("model."):]

            ok = _load_weight_mx(model, config, name, tensor,
                                 layer_dn_projs, layer_attn_projs)
            if ok:
                loaded += 1

        del weights

    # Fuse DeltaNet projections (QKV + Z + A + B → single weight)
    for layer_idx, projs in layer_dn_projs.items():
        layer = model.layers[layer_idx]
        fused = mx.concatenate([
            projs["qkv"],
            projs["z"],
            projs["a"],
            projs["b"],
        ], axis=0)
        layer.delta_net.fused_proj.weight = fused

    # Fuse attention QKV projections
    for layer_idx, projs in layer_attn_projs.items():
        layer = model.layers[layer_idx]
        fused = mx.concatenate([
            projs["q"],
            projs["k"],
            projs["v"],
        ], axis=0)
        layer.attention.fused_qkv.weight = fused

    print(f"Loaded {loaded} parameters, casting to float16...")

    # Cast all weights to float16 (more hardware-efficient than bfloat16 on MLX)
    # except router weights (stay fp32 for softmax accuracy) and norm weights
    def _cast_to_fp16(params):
        if isinstance(params, dict):
            return {k: _cast_to_fp16(v) for k, v in params.items()}
        elif isinstance(params, list):
            return [_cast_to_fp16(v) for v in params]
        elif isinstance(params, mx.array):
            if params.dtype == mx.bfloat16 or params.dtype == mx.float32:
                # Keep small tensors (norms, gates, biases) in float32
                if params.size < 10000:
                    return params.astype(mx.float32)
                return params.astype(mx.float16)
            return params
        return params

    # Apply cast to embed, lm_head
    model.embed_weight = model.embed_weight.astype(mx.float16)
    model.lm_head_weight = model.lm_head_weight.astype(mx.float16)

    # Cast layer weights
    for layer in model.layers:
        if layer.delta_net is not None:
            dn = layer.delta_net
            dn.fused_proj.weight = dn.fused_proj.weight.astype(mx.float16)
            dn.out_proj.weight = dn.out_proj.weight.astype(mx.float16)
            dn.conv_weight = dn.conv_weight.astype(mx.float16)
        if layer.attention is not None:
            attn = layer.attention
            attn.fused_qkv.weight = attn.fused_qkv.weight.astype(mx.float16)
            attn.o_proj.weight = attn.o_proj.weight.astype(mx.float16)
        moe = layer.moe
        moe.gate_up_stacked = moe.gate_up_stacked.astype(mx.float16)
        moe.down_stacked = moe.down_stacked.astype(mx.float16)
        moe.shared_gate_up.weight = moe.shared_gate_up.weight.astype(mx.float16)
        moe.shared_down.weight = moe.shared_down.weight.astype(mx.float16)

    print("Evaluating...")
    mx.eval(model.parameters())
    print("Model ready.")
    return model


def _additive_norm(w: mx.array) -> mx.array:
    """Additive parameterization: scale = 1 + weight. Cast to float32."""
    return w.astype(mx.float32) + 1.0


def _load_weight_mx(model, config, name, tensor, dn_projs, attn_projs) -> bool:
    """Load a single weight (mx.array) into the model."""
    import re

    # Embedding
    if name == "embed_tokens.weight":
        model.embed_weight = tensor
        if config.tie_word_embeddings:
            model.lm_head_weight = model.embed_weight
        return True

    # Final norm (additive)
    if name == "norm.weight":
        model.final_norm.weight = _additive_norm(tensor)
        return True

    # LM head
    if name == "lm_head.weight":
        if not config.tie_word_embeddings:
            model.lm_head_weight = tensor
        return True

    # Layer weights
    m = re.match(r"layers\.(\d+)\.(.*)", name)
    if not m:
        return False

    layer_idx = int(m.group(1))
    suffix = m.group(2)
    if layer_idx >= config.num_hidden_layers:
        return False

    layer = model.layers[layer_idx]
    layer_type = config.layer_types[layer_idx]

    # Norms (additive)
    if suffix == "input_layernorm.weight":
        layer.input_norm.weight = _additive_norm(tensor)
        return True
    if suffix == "post_attention_layernorm.weight":
        layer.post_attn_norm.weight = _additive_norm(tensor)
        return True

    # Full attention
    if layer_type == "full_attention" and suffix.startswith("self_attn."):
        return _load_attn_mx(layer, layer_idx, suffix, tensor, attn_projs)

    # DeltaNet
    if layer_type == "linear_attention" and suffix.startswith("linear_attn."):
        return _load_deltanet_mx(layer, config, layer_idx, suffix, tensor, dn_projs)

    # MoE
    if suffix.startswith("mlp."):
        return _load_moe_mx(layer, config, suffix, tensor)

    return False


def _load_attn_mx(layer, layer_idx, suffix, tensor, attn_projs):
    """Load attention weight, collecting QKV for later fusion."""
    if layer_idx not in attn_projs:
        attn_projs[layer_idx] = {}

    if suffix == "self_attn.q_proj.weight":
        attn_projs[layer_idx]["q"] = tensor
        return True
    if suffix == "self_attn.k_proj.weight":
        attn_projs[layer_idx]["k"] = tensor
        return True
    if suffix == "self_attn.v_proj.weight":
        attn_projs[layer_idx]["v"] = tensor
        return True
    if suffix == "self_attn.o_proj.weight":
        layer.attention.o_proj.weight = tensor
        return True
    if suffix == "self_attn.q_norm.weight":
        layer.attention.q_norm.weight = _additive_norm(tensor)
        return True
    if suffix == "self_attn.k_norm.weight":
        layer.attention.k_norm.weight = _additive_norm(tensor)
        return True
    return False


def _load_deltanet_mx(layer, config, layer_idx, suffix, tensor, dn_projs):
    """Load DeltaNet weight, collecting projections for later fusion."""
    dn = layer.delta_net
    if layer_idx not in dn_projs:
        dn_projs[layer_idx] = {}

    # Projections → collect for fusing
    if suffix == "linear_attn.in_proj_qkv.weight":
        dn_projs[layer_idx]["qkv"] = tensor
        return True
    if suffix == "linear_attn.in_proj_z.weight":
        dn_projs[layer_idx]["z"] = tensor
        return True
    if suffix == "linear_attn.in_proj_a.weight":
        dn_projs[layer_idx]["a"] = tensor
        return True
    if suffix == "linear_attn.in_proj_b.weight":
        dn_projs[layer_idx]["b"] = tensor
        return True

    # Conv1d
    if suffix == "linear_attn.conv1d.weight":
        if tensor.ndim == 3:
            tensor = tensor.squeeze(axis=1)
        dn.conv_weight = tensor.astype(mx.float32)
        return True
    if suffix == "linear_attn.conv1d.bias":
        dn.conv_bias = tensor.astype(mx.float32)
        return True

    # Direct parameters (keep float32 for gate precision)
    if suffix == "linear_attn.A_log":
        dn.A_log = tensor.astype(mx.float32)
        return True
    if suffix == "linear_attn.dt_bias":
        dn.dt_bias = tensor.astype(mx.float32)
        return True

    # Output
    if suffix == "linear_attn.out_proj.weight":
        dn.out_proj.weight = tensor
        return True
    if suffix == "linear_attn.norm.weight":
        dn.norm.weight = tensor.astype(mx.float32)  # NOT additive
        return True

    return False


def _load_moe_mx(layer, config, suffix, tensor):
    """Load MoE weights (mx.array)."""
    import re
    moe = layer.moe

    if suffix == "mlp.gate.weight":
        moe.router_weight = tensor.astype(mx.float32)  # fp32 for routing
        return True
    if suffix == "mlp.experts.gate_up_proj":
        moe.gate_up_stacked = tensor
        return True
    if suffix == "mlp.experts.down_proj":
        moe.down_stacked = tensor
        return True
    if suffix == "mlp.shared_expert.gate_up_proj.weight":
        moe.shared_gate_up.weight = tensor
        return True
    if suffix == "mlp.shared_expert.down_proj.weight":
        moe.shared_down.weight = tensor
        return True
    if suffix == "mlp.shared_expert_gate.weight":
        moe.shared_gate.weight = tensor
        return True

    # HF separate gate/up for shared expert
    if suffix == "mlp.shared_expert.gate_proj.weight":
        if not hasattr(_load_moe_mx, '_pending'):
            _load_moe_mx._pending = {}
        key = id(moe)
        _load_moe_mx._pending.setdefault(key, {})["gate"] = tensor
        if "up" in _load_moe_mx._pending.get(key, {}):
            combined = mx.concatenate([tensor, _load_moe_mx._pending[key]["up"]], axis=0)
            moe.shared_gate_up.weight = combined
            del _load_moe_mx._pending[key]
        return True
    if suffix == "mlp.shared_expert.up_proj.weight":
        if not hasattr(_load_moe_mx, '_pending'):
            _load_moe_mx._pending = {}
        key = id(moe)
        _load_moe_mx._pending.setdefault(key, {})["up"] = tensor
        if "gate" in _load_moe_mx._pending.get(key, {}):
            combined = mx.concatenate([_load_moe_mx._pending[key]["gate"], tensor], axis=0)
            moe.shared_gate_up.weight = combined
            del _load_moe_mx._pending[key]
        return True

    # Per-expert weights (alternative format) — skip, we use stacked
    if re.match(r"mlp\.experts\.\d+\.(gate_up_proj|down_proj)\.weight", suffix):
        return True

    return False


# ---------------------------------------------------------------------------
# Decode loop
# ---------------------------------------------------------------------------

class MLXDecoder:
    """High-level decode interface wrapping MLXQwen35.

    Uses mx.compile to fuse the ~600 GPU operations per forward pass
    into a single optimized graph, eliminating Python dispatch overhead.
    """

    def __init__(self, model: MLXQwen35, config: Qwen35Config,
                 use_compile: bool = True, max_cache_len: int = 256):
        self.model = model
        self.config = config
        self.use_compile = use_compile
        self.max_cache_len = max_cache_len

        if use_compile:
            # Enable fixed-size KV caches on all attention layers
            for layer in model.layers:
                if layer.attention is not None:
                    layer.attention.use_fixed_cache = True
                    layer.attention._cache_indices = mx.arange(max_cache_len)
            # Compile the forward pass — all shapes now constant
            self._step_fn = mx.compile(self._raw_step)
        else:
            self._step_fn = self._raw_step

    def _raw_step(self, tokens, positions, delta_states, kv_caches):
        """Forward pass (wrapped by mx.compile for decode)."""
        return self.model(tokens, positions, delta_states, kv_caches)

    def _init_state(self, fixed_cache: bool = False) -> tuple[list, list]:
        """Create initialized state (zeros) for all layers.

        Args:
            fixed_cache: If True, pre-allocate full-size KV caches (for compiled decode).
                         If False, start with empty (seq_len=0) caches (for prefill).
        """
        n = self.config.num_hidden_layers
        delta_states = []
        kv_caches = []
        for i in range(n):
            if self.config.layer_types[i] == "linear_attention":
                dn = self.model.layers[i].delta_net
                rec = mx.zeros((1, dn.num_v_heads, dn.head_k_dim, dn.head_v_dim))
                conv = mx.zeros((1, dn._qkv_dim, dn.conv_kernel_size - 1))
                delta_states.append((rec, conv))
                if fixed_cache:
                    # Dummy fixed-size KV cache (passed through, not used)
                    kv_caches.append((
                        mx.zeros((1, 2, self.max_cache_len, 256)),
                        mx.zeros((1, 2, self.max_cache_len, 256)),
                    ))
                else:
                    kv_caches.append((mx.zeros((1, 2, 0, 256)), mx.zeros((1, 2, 0, 256))))
            else:
                attn = self.model.layers[i].attention
                # Dummy DeltaNet state (passed through, not used)
                delta_states.append(
                    (mx.zeros((1, 1, 1, 1)), mx.zeros((1, 1, 1)))
                )
                if fixed_cache:
                    kv_caches.append((
                        mx.zeros((1, attn.num_kv_heads, self.max_cache_len, attn.head_dim)),
                        mx.zeros((1, attn.num_kv_heads, self.max_cache_len, attn.head_dim)),
                    ))
                else:
                    kv_caches.append((
                        mx.zeros((1, attn.num_kv_heads, 0, attn.head_dim)),
                        mx.zeros((1, attn.num_kv_heads, 0, attn.head_dim)),
                    ))
        return delta_states, kv_caches

    def prefill(self, token_ids: list[int]
                ) -> tuple[mx.array, list, list]:
        """Prefill with prompt tokens.

        Runs uncompiled with variable-size caches. If compiled decode is
        enabled, converts caches to fixed-size after prefill.

        Returns:
            (logits_last, delta_states, kv_caches)
        """
        tokens = mx.array(np.array([token_ids], dtype=np.int32))
        positions = mx.arange(len(token_ids))

        # Prefill uses variable-size caches (attention in concat mode)
        if self.use_compile:
            # Temporarily disable fixed cache for prefill
            for layer in self.model.layers:
                if layer.attention is not None:
                    layer.attention.use_fixed_cache = False

        delta_states, kv_caches = self._init_state(fixed_cache=False)
        logits, delta_states, kv_caches = self._raw_step(
            tokens, positions, delta_states, kv_caches
        )
        mx.eval(logits)
        _eval_states(delta_states, kv_caches)

        if self.use_compile:
            # Re-enable fixed cache and convert variable→fixed
            for layer in self.model.layers:
                if layer.attention is not None:
                    layer.attention.use_fixed_cache = True
            kv_caches = self._convert_to_fixed_cache(kv_caches, len(token_ids))

        return logits[:, -1, :], delta_states, kv_caches

    def _convert_to_fixed_cache(self, kv_caches, prefill_len):
        """Convert variable-size KV caches to fixed-size for compiled decode."""
        fixed = []
        for i, (k, v) in enumerate(kv_caches):
            if self.config.layer_types[i] == "full_attention":
                # Pad to max_cache_len
                pad_len = self.max_cache_len - prefill_len
                k = mx.pad(k, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
                v = mx.pad(v, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
            else:
                # DeltaNet dummy: create fixed-size placeholder
                k = mx.zeros((1, 2, self.max_cache_len, 256))
                v = mx.zeros((1, 2, self.max_cache_len, 256))
            fixed.append((k, v))
        mx.eval(*[a for kv in fixed for a in kv])
        return fixed

    def decode_step(self, token_id: int, position: int,
                    delta_states: list, kv_caches: list
                    ) -> tuple[mx.array, list, list]:
        """Single token decode step (compiled for speed).

        Returns:
            (logits, new_delta_states, new_kv_caches)
        """
        tokens = mx.array(np.array([[token_id]], dtype=np.int32))
        positions = mx.array(np.array([position], dtype=np.int32))

        logits, delta_states, kv_caches = self._step_fn(
            tokens, positions, delta_states, kv_caches
        )
        # Single eval call for all outputs (one GPU sync point)
        all_arrays = [logits]
        for ds in delta_states:
            all_arrays.extend([ds[0], ds[1]])
        for kv in kv_caches:
            all_arrays.extend([kv[0], kv[1]])
        mx.eval(*all_arrays)

        return logits[:, -1, :], delta_states, kv_caches

    def generate(self, token_ids: list[int], max_new_tokens: int = 20,
                 temperature: float = 0.0) -> list[int]:
        """Generate tokens autoregressively.

        Args:
            token_ids: Prompt token ids
            max_new_tokens: How many tokens to generate
            temperature: 0 = greedy

        Returns:
            List of generated token ids (excluding prompt)
        """
        logits, delta_states, kv_caches = self.prefill(token_ids)

        generated = []
        pos = len(token_ids)

        for _ in range(max_new_tokens):
            if temperature > 0:
                probs = mx.softmax(logits / temperature, axis=-1)
                next_token = int(mx.random.categorical(mx.log(probs + 1e-9)).item())
            else:
                next_token = int(mx.argmax(logits, axis=-1).item())

            generated.append(next_token)

            logits, delta_states, kv_caches = self.decode_step(
                next_token, pos, delta_states, kv_caches
            )
            pos += 1

        return generated


def quantize_model(model: MLXQwen35, bits: int = 4, group_size: int = 64):
    """Quantize model weights to int4/int8 for faster decode.

    Quantizes:
    - All nn.Linear layers (fused projections, output projections, shared expert)
    - Stacked expert weights (3D tensors, quantized manually)

    Keeps in float: router weights, norms, DeltaNet gates, conv weights.
    """
    # 1. Quantize all nn.Linear layers (fused_proj, out_proj, fused_qkv, etc.)
    # nn.quantize skips layers with < 32 outputs by default
    nn.quantize(model, group_size=group_size, bits=bits)

    # 2. Quantize stacked expert weights (not nn.Linear, need manual handling)
    for layer in model.layers:
        layer.moe.quantize_experts(bits=bits, group_size=group_size)

    # 3. Quantize embedding and lm_head via quantized lookup/matmul
    # Embedding: gather then dequantize
    eq, es, eb = mx.quantize(model.embed_weight, group_size=group_size, bits=bits)
    model.embed_q = eq
    model.embed_scales = es
    model.embed_biases = eb
    model._embed_quantized = True
    model._embed_group_size = group_size
    model._embed_bits = bits

    lq, ls, lb = mx.quantize(model.lm_head_weight, group_size=group_size, bits=bits)
    model.lm_head_q = lq
    model.lm_head_scales = ls
    model.lm_head_biases = lb
    model._lm_head_quantized = True
    model._lm_head_group_size = group_size
    model._lm_head_bits = bits

    # Free full-precision weights
    model.embed_weight = mx.zeros((1,))
    model.lm_head_weight = mx.zeros((1,))

    mx.eval(model.parameters())
    print(f"Quantized to int{bits} (group_size={group_size})")


def _eval_states(delta_states, kv_caches):
    """Force evaluation of all state arrays."""
    arrays = []
    for ds in delta_states:
        if ds is not None:
            arrays.extend([ds[0], ds[1]])
    for kv in kv_caches:
        if kv is not None:
            arrays.extend([kv[0], kv[1]])
    if arrays:
        mx.eval(*arrays)
