"""Qwen3.5-35B-A3B model configuration.

All hyperparameters sourced from the HuggingFace config.json at
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


# Layer type pattern: 3 linear_attention + 1 full_attention, repeated 10 times
_LAYER_TYPES: list[Literal["linear_attention", "full_attention"]] = [
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
] * 10  # 40 layers total


@dataclass
class Qwen35Config:
    """Configuration for Qwen3.5-35B-A3B (text model only).

    This is the Gated DeltaNet + MoE hybrid architecture with 35B total
    parameters and ~3B active per token.
    """

    # --- Core dimensions ---
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    vocab_size: int = 248320
    max_position_embeddings: int = 262144

    # --- Full attention (used in 1/4 of layers) ---
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    attn_output_gate: bool = True

    # --- Gated DeltaNet / linear attention (used in 3/4 of layers) ---
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    # --- MoE ---
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    router_aux_loss_coef: float = 0.001
    norm_topk_prob: bool = True

    # --- RoPE ---
    rope_theta: float = 10_000_000.0
    rope_type: str = "default"
    partial_rotary_factor: float = 0.25
    mrope_interleaved: bool = True
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])

    # --- Norms / activations ---
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    initializer_range: float = 0.02

    # --- Layer type pattern ---
    layer_types: list[str] = field(default_factory=lambda: list(_LAYER_TYPES))
    mlp_only_layers: list[int] = field(default_factory=list)

    # --- Multi-token prediction ---
    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False

    # --- Misc ---
    tie_word_embeddings: bool = False
    dtype: str = "bfloat16"

    @property
    def num_linear_attention_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def num_full_attention_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def linear_key_dim(self) -> int:
        """Total key dimension for DeltaNet: num_key_heads * key_head_dim."""
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        """Total value dimension for DeltaNet: num_value_heads * value_head_dim."""
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def full_attn_dim(self) -> int:
        """Total dimension for full attention: num_heads * head_dim."""
        return self.num_attention_heads * self.head_dim

    @property
    def rotary_dim(self) -> int:
        """Number of dimensions that get rotary embeddings (partial RoPE)."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def conv_dim(self) -> int:
        """Dimension of the depthwise convolution in DeltaNet layers.

        Conv is applied over Q, K, V, and Z (output gate) concatenated.
        key_dim * 2 (Q+K share key_dim) + value_dim * 2 (V+Z share value_dim)
        """
        return self.linear_key_dim * 2 + self.linear_value_dim * 2
