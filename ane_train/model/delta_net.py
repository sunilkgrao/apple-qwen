"""Gated DeltaNet linear attention for Qwen3.5.

Implements the Gated Delta Network from "Gated Delta Networks: Improving
Mamba2 with Delta Rule" (ICLR 2025). Used in 30/40 layers of Qwen3.5-35B-A3B
and 18/24 layers of Qwen3.5-0.8B.

The mechanism maintains a fixed-size recurrent state S of shape
[batch, num_heads, key_dim, value_dim] that is updated via the delta rule
with learned decay (alpha) and update (beta) gates. This gives O(n) scaling
with sequence length instead of O(n^2) for full attention.

HF Qwen3.5 architecture (both 0.8B and 35B):
  - Separate projections: in_proj_qkv, in_proj_z, in_proj_a, in_proj_b
  - Conv1d applies only to QKV (not Z)
  - Gated RMSNorm on output: norm(context) * silu(z)

For ANE execution, the recurrent loop and linear projections compile to
MIL programs that run on the Neural Engine, with the state persisting in
IOSurface buffers between steps.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ane_train.model.config import Qwen35Config
from ane_train.model.layers import (
    DepthwiseConv1d,
    LinearLayer,
    RMSNorm,
    l2_normalize,
    sigmoid,
    silu,
    softplus,
)


class GatedDeltaNetState:
    """Recurrent state for a single GatedDeltaNet layer.

    Holds the recurrent state matrix S and the convolution buffer.
    """

    def __init__(self, batch_size: int, num_heads: int,
                 key_head_dim: int, value_head_dim: int,
                 conv_channels: int, conv_kernel_size: int) -> None:
        self.recurrent_state = np.zeros(
            (batch_size, num_heads, key_head_dim, value_head_dim),
            dtype=np.float32,
        )
        self.conv_state = np.zeros(
            (batch_size, conv_channels, conv_kernel_size - 1),
            dtype=np.float32,
        )


class GatedDeltaNet:
    """Gated DeltaNet linear attention layer.

    Uses separate projections matching HF Qwen3.5 architecture:
    - in_proj_qkv: projects to Q, K, V concatenated
    - in_proj_z: projects to Z (output gate)
    - in_proj_a: projects to alpha (decay gate)
    - in_proj_b: projects to beta (update gate)
    - conv1d: causal depthwise conv on QKV only
    - L2-normalized Q/K with delta rule recurrent update
    - Gated RMSNorm output: norm(context) * silu(z)
    """

    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        self.config = config
        self.layer_idx = layer_idx

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim

        key_dim = self.num_k_heads * self.head_k_dim      # 16 * 128 = 2048
        value_dim = self.num_v_heads * self.head_v_dim     # 32 * 128 = 4096

        # Separate input projections (HF Qwen3.5 format)
        qkv_dim = key_dim * 2 + value_dim  # Q + K + V
        self.in_proj_qkv = LinearLayer(config.hidden_size, qkv_dim)
        self.in_proj_z = LinearLayer(config.hidden_size, value_dim)
        self.in_proj_a = LinearLayer(config.hidden_size, self.num_v_heads)
        self.in_proj_b = LinearLayer(config.hidden_size, self.num_v_heads)

        # Short convolution (causal, depthwise, kernel_size=4) on QKV only
        self.conv = DepthwiseConv1d(qkv_dim, config.linear_conv_kernel_dim)

        # Learnable parameters for alpha gate
        self.A_log = np.ones(self.num_v_heads, dtype=np.float32) * 0.5
        self.dt_bias = np.zeros(self.num_v_heads, dtype=np.float32)

        # Output normalization and projection
        self.norm = RMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = LinearLayer(value_dim, config.hidden_size)

        # Fused projection weight (set by fuse_input_projections())
        self._fused_weight: Optional[np.ndarray] = None
        self._qkv_dim = qkv_dim
        self._z_dim = value_dim
        self._a_dim = self.num_v_heads
        self._b_dim = self.num_v_heads

    def fuse_input_projections(self) -> None:
        """Fuse 4 input projections into a single matmul for decode.

        Stacks in_proj_qkv, in_proj_z, in_proj_a, in_proj_b weights into
        one [total_out_dim, hidden_size] matrix. Replaces 4 matmuls with 1.
        """
        if self._fused_weight is not None:
            return
        self._fused_weight = np.concatenate([
            self.in_proj_qkv.weight,  # [qkv_dim, hidden]
            self.in_proj_z.weight,    # [z_dim, hidden]
            self.in_proj_a.weight,    # [a_dim, hidden]
            self.in_proj_b.weight,    # [b_dim, hidden]
        ], axis=0)  # [total, hidden]

    def _recurrent_step(self, q: np.ndarray, k: np.ndarray, v: np.ndarray,
                        alpha_log: np.ndarray, beta: np.ndarray,
                        state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Single recurrent step of the delta rule update.

        Args:
            q: [batch, num_k_heads, head_k_dim]
            k: [batch, num_k_heads, head_k_dim]
            v: [batch, num_v_heads, head_v_dim]
            alpha_log: [batch, num_v_heads]
            beta: [batch, num_v_heads]
            state: [batch, num_v_heads, head_k_dim, head_v_dim]

        Returns:
            output: [batch, num_v_heads, head_v_dim]
            new_state: [batch, num_v_heads, head_k_dim, head_v_dim]
        """
        # Expand k to match v heads (GQA-like: v_heads = k_heads * groups)
        groups = self.num_v_heads // self.num_k_heads
        k_expanded = np.repeat(k, groups, axis=1)  # [B, num_v_heads, head_k_dim]
        q_expanded = np.repeat(q, groups, axis=1)  # [B, num_v_heads, head_k_dim]

        # L2 normalize Q and K
        q_norm = l2_normalize(q_expanded, axis=-1) / (self.head_k_dim ** 0.5)
        k_norm = l2_normalize(k_expanded, axis=-1)

        # Decay: alpha = exp(alpha_log)
        alpha = np.exp(alpha_log)  # [B, num_v_heads]

        # State decay: S *= alpha
        state = state * alpha[:, :, np.newaxis, np.newaxis]

        # Retrieve from memory: v_hat = S^T @ k  (what memory predicts for this key)
        v_hat = np.einsum("bhkv,bhk->bhv", state, k_norm)

        # Delta: prediction error scaled by beta
        delta = (v - v_hat) * beta[:, :, np.newaxis]  # [B, H, Dv]

        # Update state: S += k^T @ delta
        state = state + np.einsum("bhk,bhv->bhkv", k_norm, delta)

        # Read from state: output = S^T @ q
        output = np.einsum("bhkv,bhk->bhv", state, q_norm)

        return output, state

    def __call__(self, hidden_states: np.ndarray,
                 state: Optional[GatedDeltaNetState] = None
                 ) -> tuple[np.ndarray, Optional[GatedDeltaNetState]]:
        """Forward pass.

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            state: Recurrent state from previous step, or None.

        Returns:
            (output, new_state):
                output: [batch, seq_len, hidden_size]
                new_state: Updated GatedDeltaNetState
        """
        batch, seq_len, _ = hidden_states.shape

        # Input projections: fused (1 matmul) or separate (4 matmuls)
        if self._fused_weight is not None:
            # Fused: single matmul, then slice
            fused_out = hidden_states @ self._fused_weight.T  # [B, S, total_dim]
            d0 = self._qkv_dim
            d1 = d0 + self._z_dim
            d2 = d1 + self._a_dim
            qkv_raw = fused_out[..., :d0]
            z_raw = fused_out[..., d0:d1]
            a_raw = fused_out[..., d1:d2]
            b_raw = fused_out[..., d2:]
        else:
            # Separate projections (HF Qwen3.5 format)
            qkv_raw = self.in_proj_qkv(hidden_states)  # [B, S, qkv_dim]
            z_raw = self.in_proj_z(hidden_states)       # [B, S, value_dim]
            b_raw = self.in_proj_b(hidden_states)       # [B, S, num_v_heads]
            a_raw = self.in_proj_a(hidden_states)       # [B, S, num_v_heads]

        # Conv applies ONLY to QKV
        conv_state = state.conv_state if state is not None else None
        qkv, new_conv_state = self.conv(qkv_raw, conv_state)
        qkv = silu(qkv)

        # Z: no conv, just reshape
        z = z_raw.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        # Split QKV
        key_dim = self.num_k_heads * self.head_k_dim
        value_dim = self.num_v_heads * self.head_v_dim

        q = qkv[..., :key_dim].reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = qkv[..., key_dim:2*key_dim].reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        v = qkv[..., 2*key_dim:].reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        # Gates
        beta = sigmoid(b_raw)
        alpha_log = -np.exp(self.A_log) * softplus(a_raw + self.dt_bias)

        # Initialize state if needed
        if state is None:
            state = GatedDeltaNetState(
                batch, self.num_v_heads, self.head_k_dim, self.head_v_dim,
                self.conv.channels, self.conv.kernel_size,
            )
        recurrent_state = state.recurrent_state.copy()

        # Recurrent processing (token by token)
        outputs = []
        for t in range(seq_len):
            out_t, recurrent_state = self._recurrent_step(
                q[:, t], k[:, t], v[:, t],
                alpha_log[:, t], beta[:, t],
                recurrent_state,
            )
            outputs.append(out_t)

        # Stack: [B, S, num_v_heads, head_v_dim]
        context = np.stack(outputs, axis=1)

        # Per-head normalization + output gating with SiLU
        context = self.norm(context)
        context = context * silu(z)

        # Flatten heads and project
        context = context.reshape(batch, seq_len, -1)  # [B, S, value_dim]
        output = self.out_proj(context)

        # Update state
        new_state = GatedDeltaNetState(
            batch, self.num_v_heads, self.head_k_dim, self.head_v_dim,
            self.conv.channels, self.conv.kernel_size,
        )
        new_state.recurrent_state = recurrent_state
        new_state.conv_state = new_conv_state

        return output, new_state

    def get_mil_ops(self) -> list[dict]:
        """Return MIL operation descriptors for ANE compilation.

        Each operation maps to an ANE kernel. The ANE compiles these into
        a fused program via _ANEInMemoryModelDescriptor.

        Returns:
            List of dicts describing each MIL operation with op type,
            input/output shapes, and parameters.
        """
        key_dim = self.num_k_heads * self.head_k_dim
        value_dim = self.num_v_heads * self.head_v_dim
        qkv_dim = key_dim * 2 + value_dim
        h = self.config.hidden_size

        return [
            # QKV projection as 1x1 conv
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_deltanet_qkv",
                "in_channels": h,
                "out_channels": qkv_dim,
                "kernel": (1, 1),
                "weights_shape": (qkv_dim, h, 1, 1),
            },
            # Z projection
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_deltanet_z",
                "in_channels": h,
                "out_channels": value_dim,
                "kernel": (1, 1),
                "weights_shape": (value_dim, h, 1, 1),
            },
            # A and B gate projections
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_deltanet_a",
                "in_channels": h,
                "out_channels": self.num_v_heads,
                "kernel": (1, 1),
                "weights_shape": (self.num_v_heads, h, 1, 1),
            },
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_deltanet_b",
                "in_channels": h,
                "out_channels": self.num_v_heads,
                "kernel": (1, 1),
                "weights_shape": (self.num_v_heads, h, 1, 1),
            },
            # Depthwise causal conv1d on QKV
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_deltanet_conv",
                "in_channels": qkv_dim,
                "out_channels": qkv_dim,
                "kernel": (1, self.config.linear_conv_kernel_dim),
                "groups": qkv_dim,
                "weights_shape": (qkv_dim, 1, 1, self.config.linear_conv_kernel_dim),
            },
            # Recurrent delta rule step (element-wise + matmul)
            {
                "op": "custom_recurrent",
                "name": f"layer{self.layer_idx}_deltanet_recurrent",
                "state_shape": (self.num_v_heads, self.head_k_dim, self.head_v_dim),
                "note": "Decay, delta, state update compiled as fused kernel",
            },
            # Output projection as 1x1 conv
            {
                "op": "conv",
                "name": f"layer{self.layer_idx}_deltanet_out",
                "in_channels": value_dim,
                "out_channels": h,
                "kernel": (1, 1),
                "weights_shape": (h, value_dim, 1, 1),
            },
        ]
