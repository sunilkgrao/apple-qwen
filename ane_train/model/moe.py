"""Mixture of Experts for Qwen3.5-35B-A3B.

256 total experts with top-8 routing + 1 shared expert per layer.
Each expert has a SwiGLU FFN with intermediate_size=512.
The shared expert runs unconditionally with its own gate.

For ANE execution:
- Router/gating runs on CPU (small softmax over 256 experts)
- Selected expert FFNs compile to ANE (only 8 + 1 shared active)
- Load balancing loss computed on CPU during training
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ane_train.model.config import Qwen35Config
from ane_train.model.layers import LinearLayer, silu, sigmoid


class ExpertFFN:
    """Single expert FFN with SwiGLU activation.

    Architecture: gate_up_proj -> SiLU(gate) * up -> down_proj
    With intermediate_size=512 and hidden_size=2048.
    """

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        # Combined gate+up projection
        self.gate_up_proj = LinearLayer(hidden_size, intermediate_size * 2, bias=False)
        self.down_proj = LinearLayer(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Args:
            x: [..., hidden_size]

        Returns:
            [..., hidden_size]
        """
        gate_up = self.gate_up_proj(x)  # [..., intermediate_size * 2]
        gate, up = np.split(gate_up, 2, axis=-1)
        return self.down_proj(silu(gate) * up)


class TopKRouter:
    """Top-K expert routing with load balancing.

    Routes each token to top-8 of 256 experts based on softmax scores.
    Includes auxiliary load balancing loss for training.
    """

    def __init__(self, hidden_size: int, num_experts: int,
                 num_experts_per_tok: int, aux_loss_coef: float = 0.001,
                 norm_topk_prob: bool = True) -> None:
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.aux_loss_coef = aux_loss_coef
        self.norm_topk_prob = norm_topk_prob

        self.weight = np.zeros((num_experts, hidden_size), dtype=np.float32)
        self._last_aux_loss: float = 0.0

    def __call__(self, hidden_states: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Route tokens to experts.

        Args:
            hidden_states: [num_tokens, hidden_size]

        Returns:
            (top_indices, top_weights, router_logits):
                top_indices: [num_tokens, num_experts_per_tok] expert indices
                top_weights: [num_tokens, num_experts_per_tok] normalized weights
                router_logits: [num_tokens, num_experts] raw logits (for aux loss)
        """
        # Compute router logits
        logits = hidden_states @ self.weight.T  # [tokens, num_experts]

        # Softmax to get routing probabilities
        logits_shifted = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits_shifted)
        probs = probs / (np.sum(probs, axis=-1, keepdims=True) + 1e-9)

        # Top-k selection
        top_indices = np.argpartition(-probs, self.num_experts_per_tok, axis=-1
                                       )[:, :self.num_experts_per_tok]
        # Gather the top-k weights
        top_weights = np.take_along_axis(probs, top_indices, axis=-1)

        # Sort by weight within the selected top-k for determinism
        sort_idx = np.argsort(-top_weights, axis=-1)
        top_indices = np.take_along_axis(top_indices, sort_idx, axis=-1)
        top_weights = np.take_along_axis(top_weights, sort_idx, axis=-1)

        # Normalize top-k weights to sum to 1
        if self.norm_topk_prob:
            top_weights = top_weights / (np.sum(top_weights, axis=-1, keepdims=True) + 1e-9)

        # Compute auxiliary load balancing loss
        self._compute_aux_loss(top_indices, probs)

        return top_indices, top_weights, logits

    def _compute_aux_loss(self, top_indices: np.ndarray, probs: np.ndarray) -> None:
        """Compute load balancing auxiliary loss.

        loss = num_experts * sum(fraction_tokens_i * mean_prob_i)
        Encourages uniform expert utilization.
        """
        num_tokens = top_indices.shape[0]
        if num_tokens == 0:
            self._last_aux_loss = 0.0
            return

        # Fraction of tokens routed to each expert
        expert_counts = np.zeros(self.num_experts, dtype=np.float32)
        for i in range(self.num_experts_per_tok):
            np.add.at(expert_counts, top_indices[:, i], 1.0)
        tokens_per_expert = expert_counts / (num_tokens * self.num_experts_per_tok)

        # Mean routing probability per expert
        prob_per_expert = np.mean(probs, axis=0)

        self._last_aux_loss = float(
            self.num_experts * np.sum(tokens_per_expert * prob_per_expert)
            * self.aux_loss_coef
        )

    @property
    def aux_loss(self) -> float:
        """Return the most recently computed auxiliary loss."""
        return self._last_aux_loss


class SharedExpert:
    """Shared expert that runs for every token unconditionally.

    Has its own sigmoid gate that scales its contribution.
    """

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        self.ffn = ExpertFFN(hidden_size, intermediate_size)
        self.gate = LinearLayer(hidden_size, 1, bias=False)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Forward pass.

        Args:
            x: [..., hidden_size]

        Returns:
            [..., hidden_size]
        """
        gate_val = sigmoid(self.gate(x))  # [..., 1]
        return gate_val * self.ffn(x)


class SparseMoEBlock:
    """Full MoE block: router + 256 experts + 1 shared expert.

    Forward pass:
    1. Router selects top-8 experts per token (runs on CPU)
    2. Selected expert FFNs process the token (compile to ANE)
    3. Weighted sum of expert outputs
    4. Add shared expert output

    For a batch of tokens, different tokens may route to different experts.
    Only the selected experts are actually computed.

    Optimization: expert weights are pre-stacked into contiguous arrays
    [num_experts, ...] for fast fancy-indexing during decode.
    """

    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.intermediate_size = config.moe_intermediate_size

        # Router (CPU)
        self.router = TopKRouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            aux_loss_coef=config.router_aux_loss_coef,
            norm_topk_prob=config.norm_topk_prob,
        )

        # Expert FFNs
        self.experts = [
            ExpertFFN(config.hidden_size, config.moe_intermediate_size)
            for _ in range(config.num_experts)
        ]

        # Shared expert (always active)
        self.shared_expert = SharedExpert(
            config.hidden_size, config.shared_expert_intermediate_size
        )

        # Pre-stacked expert weights (set by prestack_weights() or weight loader)
        self.gate_up_stacked: Optional[np.ndarray] = None  # [num_experts, inter*2, hidden]
        self.down_stacked: Optional[np.ndarray] = None      # [num_experts, hidden, inter]

    def prestack_weights(self) -> None:
        """Pre-stack all expert weights into contiguous arrays.

        Creates gate_up_stacked [num_experts, inter*2, hidden] and
        down_stacked [num_experts, hidden, inter] from individual expert
        weight arrays. This enables fast fancy-indexing for batched decode.

        Individual expert weight references are updated to be views into
        the stacked arrays (no extra memory).
        """
        if self.gate_up_stacked is not None:
            return  # Already stacked

        n = len(self.experts)
        dtype = self.experts[0].gate_up_proj.weight.dtype

        gate_up = np.empty(
            (n, self.intermediate_size * 2, self.config.hidden_size), dtype=dtype
        )
        down = np.empty(
            (n, self.config.hidden_size, self.intermediate_size), dtype=dtype
        )

        for i, expert in enumerate(self.experts):
            gate_up[i] = expert.gate_up_proj.weight
            down[i] = expert.down_proj.weight

        # Point individual expert weights to views of stacked arrays
        for i, expert in enumerate(self.experts):
            expert.gate_up_proj.weight = gate_up[i]
            expert.down_proj.weight = down[i]

        self.gate_up_stacked = gate_up
        self.down_stacked = down

    def __call__(self, hidden_states: np.ndarray) -> tuple[np.ndarray, float]:
        """Forward pass.

        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            (output, aux_loss):
                output: [batch, seq_len, hidden_size]
                aux_loss: Router auxiliary load balancing loss
        """
        batch, seq_len, hidden_size = hidden_states.shape

        # Flatten batch*seq for routing
        flat = hidden_states.reshape(-1, hidden_size)  # [tokens, hidden]
        num_tokens = flat.shape[0]

        # Route (CPU)
        top_indices, top_weights, _ = self.router(flat)
        # top_indices: [tokens, 8], top_weights: [tokens, 8]

        # Compute selected expert outputs
        output = np.zeros_like(flat)

        if num_tokens <= 4 and self.gate_up_stacked is not None:
            # Batched decode path: process each token's active experts together
            self._batched_moe(flat, top_indices, top_weights, output)
        else:
            # Prefill path: group tokens by expert
            self._grouped_moe(flat, top_indices, top_weights, output)

        # Shared expert (always active, all tokens)
        shared_out = self.shared_expert(flat)
        output = output + shared_out

        output = output.reshape(batch, seq_len, hidden_size)
        return output, self.router.aux_loss

    def _batched_moe(
        self,
        flat: np.ndarray,
        top_indices: np.ndarray,
        top_weights: np.ndarray,
        output: np.ndarray,
    ) -> None:
        """Batched MoE for decode: batch all active experts per token.

        Instead of looping over 256 experts, directly indexes the 8 active
        experts per token and computes them via batched matmul.
        3 batched ops replace 8*3=24 sequential matmuls per token.
        """
        inter = self.intermediate_size
        for t in range(flat.shape[0]):
            active_ids = top_indices[t]    # [num_experts_per_tok]
            active_wts = top_weights[t]    # [num_experts_per_tok]
            x_vec = flat[t]                # [hidden_size]

            # Fancy-index pre-stacked weights for active experts
            w_gate_up = self.gate_up_stacked[active_ids]  # [8, inter*2, hidden]
            w_down = self.down_stacked[active_ids]        # [8, hidden, inter]

            # Batched gate_up: [8, inter*2] = [8, inter*2, hidden] @ [hidden]
            gate_up = w_gate_up @ x_vec
            gate = gate_up[:, :inter]
            up = gate_up[:, inter:]
            activated = silu(gate) * up  # [8, inter]

            # Batched down: [8, hidden] via einsum (batched matvec)
            expert_outs = np.einsum('ehi,ei->eh', w_down, activated)

            # Weighted sum
            output[t] = (active_wts[:, np.newaxis] * expert_outs).sum(axis=0)

    def _grouped_moe(
        self,
        flat: np.ndarray,
        top_indices: np.ndarray,
        top_weights: np.ndarray,
        output: np.ndarray,
    ) -> None:
        """Grouped MoE for prefill: group tokens by expert for efficiency.

        For multi-token inputs, groups tokens that route to the same expert
        and runs each expert once on its batch. Only iterates over experts
        that actually have tokens routed to them.
        """
        # Find which experts are actually used
        unique_experts = np.unique(top_indices)

        for expert_idx in unique_experts:
            mask = (top_indices == expert_idx)  # [tokens, 8]
            token_indices = np.where(mask.any(axis=1))[0]

            if len(token_indices) == 0:
                continue

            expert_input = flat[token_indices]
            expert_output = self.experts[expert_idx](expert_input)

            weights_for_expert = np.where(
                mask[token_indices], top_weights[token_indices], 0.0
            )
            weight_sum = weights_for_expert.sum(axis=1, keepdims=True)
            output[token_indices] += expert_output * weight_sum

    def get_mil_ops(self) -> list[dict]:
        """Return MIL operation descriptors for expert FFNs.

        Router runs on CPU; expert FFNs compile to ANE.
        Only active experts are dispatched per token.
        """
        h = self.config.hidden_size
        inter = self.config.moe_intermediate_size

        ops = []
        # Each active expert's FFN (dispatched dynamically)
        ops.append({
            "op": "conv",
            "name": f"layer{self.layer_idx}_expert_gate_up",
            "in_channels": h,
            "out_channels": inter * 2,
            "kernel": (1, 1),
            "note": "Shared weight shape; expert index selects weights at runtime",
            "weights_shape": (inter * 2, h, 1, 1),
        })
        ops.append({
            "op": "conv",
            "name": f"layer{self.layer_idx}_expert_down",
            "in_channels": inter,
            "out_channels": h,
            "kernel": (1, 1),
            "weights_shape": (h, inter, 1, 1),
        })
        # Shared expert
        ops.append({
            "op": "conv",
            "name": f"layer{self.layer_idx}_shared_expert_gate_up",
            "in_channels": h,
            "out_channels": self.config.shared_expert_intermediate_size * 2,
            "kernel": (1, 1),
        })
        ops.append({
            "op": "conv",
            "name": f"layer{self.layer_idx}_shared_expert_down",
            "in_channels": self.config.shared_expert_intermediate_size,
            "out_channels": h,
            "kernel": (1, 1),
        })
        return ops
