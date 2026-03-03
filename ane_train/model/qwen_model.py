"""Full Qwen3.5-35B-A3B model assembly.

Wires together all components into a complete model:
- Token embedding
- 40 decoder layers (30 DeltaNet + 10 full attention, each with MoE)
- Final RMSNorm
- LM head

For ANE execution, the model runs layer-by-layer:
- DeltaNet attention + expert FFNs execute on ANE via MIL programs
- Full attention (Q@K^T, softmax, scores@V) also on ANE
- MoE routing (small softmax over 256 classes) runs on CPU
- Data transfers between layers via IOSurface buffers
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ane_train.model.attention import FullAttention, KVCache
from ane_train.model.config import Qwen35Config
from ane_train.model.delta_net import GatedDeltaNet, GatedDeltaNetState
from ane_train.model.layers import Embedding, LMHead, RMSNorm
from ane_train.model.moe import SparseMoEBlock


class DecoderLayer:
    """Single transformer decoder layer.

    Selects between GatedDeltaNet (linear_attention) and FullAttention
    based on the layer_type in config. Both are followed by MoE FFN.

    Architecture:
        residual = x
        x = input_norm(x)
        x = token_mixer(x)  # DeltaNet or full attention
        x = residual + x
        residual = x
        x = post_attn_norm(x)
        x = moe(x)
        x = residual + x
    """

    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]

        # Pre-attention norm
        self.input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Token mixer: DeltaNet or full attention
        if self.layer_type == "linear_attention":
            self.delta_net = GatedDeltaNet(config, layer_idx)
            self.attention: Optional[FullAttention] = None
        else:
            self.attention = FullAttention(config, layer_idx)
            self.delta_net: Optional[GatedDeltaNet] = None

        # Post-attention norm
        self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # MoE FFN
        self.moe = SparseMoEBlock(config, layer_idx)

    def __call__(
        self,
        hidden_states: np.ndarray,
        positions: np.ndarray,
        attention_mask: Optional[np.ndarray] = None,
        delta_net_state: Optional[GatedDeltaNetState] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> tuple[np.ndarray, float, Optional[GatedDeltaNetState], Optional[KVCache]]:
        """Forward pass.

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            positions: [seq_len] integer positions
            attention_mask: Optional additive mask for full attention
            delta_net_state: Recurrent state for DeltaNet layers
            kv_cache: KV cache for full attention layers

        Returns:
            (output, aux_loss, delta_net_state, kv_cache)
        """
        # Pre-norm + token mixer
        residual = hidden_states
        normed = self.input_norm(hidden_states)

        new_delta_state = None
        new_kv_cache = None

        if self.layer_type == "linear_attention":
            mixer_out, new_delta_state = self.delta_net(normed, delta_net_state)
        else:
            mixer_out, new_kv_cache = self.attention(
                normed, positions, attention_mask, kv_cache)

        hidden_states = residual + mixer_out

        # Post-norm + MoE
        residual = hidden_states
        normed = self.post_attn_norm(hidden_states)
        moe_out, aux_loss = self.moe(normed)
        hidden_states = residual + moe_out

        return hidden_states, aux_loss, new_delta_state, new_kv_cache


class Qwen35Model:
    """Qwen3.5-35B-A3B transformer (without LM head).

    Embedding -> 40 decoder layers -> final norm.
    """

    def __init__(self, config: Qwen35Config) -> None:
        self.config = config

        self.embed = Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ]
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        input_ids: np.ndarray,
        positions: Optional[np.ndarray] = None,
        attention_mask: Optional[np.ndarray] = None,
        delta_net_states: Optional[list[Optional[GatedDeltaNetState]]] = None,
        kv_caches: Optional[list[Optional[KVCache]]] = None,
    ) -> tuple[np.ndarray, float, list[Optional[GatedDeltaNetState]], list[Optional[KVCache]]]:
        """Forward pass through the full transformer.

        Args:
            input_ids: [batch, seq_len] integer token ids
            positions: [seq_len] position indices (auto-generated if None)
            attention_mask: Optional additive mask
            delta_net_states: Per-layer recurrent states (length = num_layers)
            kv_caches: Per-layer KV caches (length = num_layers)

        Returns:
            (hidden_states, total_aux_loss, delta_net_states, kv_caches)
        """
        batch, seq_len = input_ids.shape

        if positions is None:
            positions = np.arange(seq_len, dtype=np.int64)

        if delta_net_states is None:
            delta_net_states = [None] * self.config.num_hidden_layers
        if kv_caches is None:
            kv_caches = [None] * self.config.num_hidden_layers

        hidden_states = self.embed(input_ids)
        total_aux_loss = 0.0

        new_delta_states: list[Optional[GatedDeltaNetState]] = []
        new_kv_caches: list[Optional[KVCache]] = []

        for i, layer in enumerate(self.layers):
            hidden_states, aux_loss, ds, kv = layer(
                hidden_states, positions, attention_mask,
                delta_net_states[i], kv_caches[i],
            )
            total_aux_loss += aux_loss
            new_delta_states.append(ds)
            new_kv_caches.append(kv)

        hidden_states = self.final_norm(hidden_states)

        return hidden_states, total_aux_loss, new_delta_states, new_kv_caches


class Qwen35ForCausalLM:
    """Qwen3.5-35B-A3B for causal language modeling.

    Full model with LM head for next-token prediction.
    """

    def __init__(self, config: Qwen35Config) -> None:
        self.config = config
        self.model = Qwen35Model(config)

        if config.tie_word_embeddings:
            self.lm_head = LMHead(
                config.hidden_size, config.vocab_size,
                tied_weight=self.model.embed.weight,
            )
        else:
            self.lm_head = LMHead(config.hidden_size, config.vocab_size)

    def __call__(
        self,
        input_ids: np.ndarray,
        positions: Optional[np.ndarray] = None,
        attention_mask: Optional[np.ndarray] = None,
        delta_net_states: Optional[list[Optional[GatedDeltaNetState]]] = None,
        kv_caches: Optional[list[Optional[KVCache]]] = None,
    ) -> tuple[np.ndarray, float, list[Optional[GatedDeltaNetState]], list[Optional[KVCache]]]:
        """Forward pass.

        Args:
            input_ids: [batch, seq_len]
            positions: [seq_len] (auto-generated if None)
            attention_mask: Optional additive mask
            delta_net_states: Per-layer DeltaNet recurrent states
            kv_caches: Per-layer KV caches

        Returns:
            (logits, total_aux_loss, delta_net_states, kv_caches)
                logits: [batch, seq_len, vocab_size]
        """
        hidden_states, aux_loss, delta_states, kv_caches = self.model(
            input_ids, positions, attention_mask, delta_net_states, kv_caches,
        )
        logits = self.lm_head(hidden_states)
        return logits, aux_loss, delta_states, kv_caches

    def forward(
        self,
        tokens: np.ndarray,
        grad_state: Optional["GradientState"] = None,
    ) -> np.ndarray:
        """Forward pass matching ModelProtocol expected by Trainer.

        Args:
            tokens: [seq_len] integer token IDs (1D) or [batch, seq_len] (2D)
            grad_state: Optional GradientState for caching activations during training

        Returns:
            logits: [seq_len, vocab_size] or [batch, seq_len, vocab_size]
        """
        if tokens.ndim == 1:
            input_ids = tokens[np.newaxis, :]  # Add batch dim
        else:
            input_ids = tokens

        logits, aux_loss, delta_states, kv_caches = self(input_ids)

        if tokens.ndim == 1:
            return logits[0]  # Remove batch dim -> [seq_len, vocab_size]
        return logits

    def get_base_weights(self) -> dict[str, np.ndarray]:
        """Collect all weight matrices into a dict for backward pass.

        Returns:
            Dict mapping weight names to numpy arrays.
        """
        weights: dict[str, np.ndarray] = {}

        # Embedding
        weights["embedding"] = self.model.embed.weight

        # Per-layer weights
        for i, layer in enumerate(self.model.layers):
            prefix = f"layer_{i}"

            # Norms
            weights[f"{prefix}.input_norm"] = layer.input_norm.weight
            weights[f"{prefix}.post_attn_norm"] = layer.post_attn_norm.weight

            # Attention projections
            if layer.attention is not None:
                weights[f"{prefix}.q_proj"] = layer.attention.q_proj.weight
                weights[f"{prefix}.k_proj"] = layer.attention.k_proj.weight
                weights[f"{prefix}.v_proj"] = layer.attention.v_proj.weight
                weights[f"{prefix}.o_proj"] = layer.attention.o_proj.weight

            # DeltaNet projections
            if layer.delta_net is not None:
                weights[f"{prefix}.qkvz_proj"] = layer.delta_net.in_proj_qkvz.weight

            # MoE router
            weights[f"{prefix}.router"] = layer.moe.router.weight

        # Final norm and LM head
        weights["final_norm"] = self.model.final_norm.weight
        weights["classifier"] = self.lm_head.weight

        return weights

    def get_all_mil_ops(self) -> list[dict]:
        """Collect all MIL operation descriptors for the full model.

        Used by MILCompiler to build the ANE compute graph layer by layer.
        """
        ops = []
        for layer in self.model.layers:
            if layer.delta_net is not None:
                ops.extend(layer.delta_net.get_mil_ops())
            if layer.attention is not None:
                ops.extend(layer.attention.get_mil_ops())
            ops.extend(layer.moe.get_mil_ops())
        return ops

    def count_parameters(self) -> int:
        """Count total parameters (approximate from config)."""
        from ane_train.model.weight_loader import get_total_params
        return get_total_params(self.config)["total"]

    def count_active_parameters(self) -> int:
        """Estimate active parameters per token.

        Active = embedding lookup + attention/deltanet layer + 8 routed experts
        + 1 shared expert + norms + lm_head.
        """
        h = self.config.hidden_size
        v = self.config.vocab_size

        # Per token, one layer's attention or deltanet is active
        # Plus 8 experts + 1 shared expert from MoE
        expert_params = (
            h * self.config.moe_intermediate_size * 2
            + self.config.moe_intermediate_size * h
        )
        active_expert_params = expert_params * (self.config.num_experts_per_tok + 1)

        # Rough per-layer active params
        # DeltaNet layers
        key_dim = self.config.linear_key_dim
        value_dim = self.config.linear_value_dim
        qkvz_dim = key_dim * 2 + value_dim * 2
        delta_active = (
            h * qkvz_dim + h * (self.config.linear_num_value_heads * 2)
            + qkvz_dim * self.config.linear_conv_kernel_dim
            + value_dim * h
        )

        # Full attention layers
        attn_active = (
            h * (self.config.num_attention_heads * self.config.head_dim * 2)
            + h * (self.config.num_key_value_heads * self.config.head_dim) * 2
            + (self.config.num_attention_heads * self.config.head_dim) * h
        )

        n_delta = self.config.num_linear_attention_layers
        n_attn = self.config.num_full_attention_layers

        total_active = (
            v * h  # embedding
            + delta_active * n_delta
            + attn_active * n_attn
            + active_expert_params * self.config.num_hidden_layers
            + h * 2 * self.config.num_hidden_layers  # norms
            + h  # final norm
            + v * h  # lm_head
        )

        return total_active
