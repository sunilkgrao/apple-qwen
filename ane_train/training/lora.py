"""LoRA (Low-Rank Adaptation) for ANE-accelerated fine-tuning.

Implements LoRA adapters that inject low-rank A and B matrices into
linear projections. Only the LoRA parameters are trained; base model
weights remain frozen.

For a linear layer y = Wx, LoRA modifies it to:
    y = Wx + (B @ A)x * (alpha / rank)

where A: [rank, in_dim], B: [out_dim, rank] are the trainable adapters.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class LoRAConfig:
    """Configuration for LoRA adapters."""
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
    ])
    # Whether to also apply LoRA to FFN layers (gate/up/down projections)
    apply_to_ffn: bool = False
    # Initialization: "kaiming" for A, zeros for B (standard LoRA)
    init_method: str = "kaiming"

    @property
    def scaling(self) -> float:
        """LoRA scaling factor: alpha / rank."""
        return self.alpha / self.rank

    def all_target_modules(self) -> list[str]:
        """Return all target module names including FFN if enabled."""
        modules = list(self.target_modules)
        if self.apply_to_ffn:
            modules.extend(["gate_proj", "up_proj", "down_proj"])
        return modules


class LoRALinear:
    """A single LoRA adapter for one linear projection.

    Stores the low-rank matrices A and B, and computes the LoRA
    delta: delta_y = (B @ A @ x) * scaling.

    A is initialized with Kaiming uniform, B with zeros, so the
    initial LoRA contribution is zero.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        scaling: float,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scaling = scaling
        self.dropout = dropout

        rng = rng or np.random.default_rng(42)

        # A: [rank, in_dim] — Kaiming uniform initialization
        bound = 1.0 / math.sqrt(in_dim)
        self.A = rng.uniform(-bound, bound, (rank, in_dim)).astype(np.float32)

        # B: [out_dim, rank] — zero initialization (LoRA starts at zero)
        self.B = np.zeros((out_dim, rank), dtype=np.float32)

        # Gradient accumulators
        self.grad_A = np.zeros_like(self.A)
        self.grad_B = np.zeros_like(self.B)

        # Activation cache for backward pass
        self._cached_input: Optional[np.ndarray] = None
        self._cached_Ax: Optional[np.ndarray] = None
        self._dropout_mask: Optional[np.ndarray] = None

    @property
    def num_params(self) -> int:
        return self.rank * (self.in_dim + self.out_dim)

    @property
    def memory_bytes(self) -> int:
        """Memory for parameters + gradients in bytes (float32)."""
        return self.num_params * 2 * 4  # params + grads, 4 bytes each

    def forward(
        self,
        x: np.ndarray,
        training: bool = True,
    ) -> np.ndarray:
        """Compute LoRA delta: (B @ A @ x) * scaling.

        Args:
            x: Input tensor [seq_len, in_dim] or [batch, seq_len, in_dim]
            training: If True, cache activations for backward and apply dropout.

        Returns:
            LoRA delta [same shape as x but last dim = out_dim]
        """
        # x @ A^T: [*, in_dim] @ [in_dim, rank] -> [*, rank]
        Ax = x @ self.A.T

        if training and self.dropout > 0.0:
            rng = np.random.default_rng()
            self._dropout_mask = (
                rng.random(Ax.shape) > self.dropout
            ).astype(np.float32) / (1.0 - self.dropout)
            Ax = Ax * self._dropout_mask
        else:
            self._dropout_mask = None

        # Ax @ B^T: [*, rank] @ [rank, out_dim] -> [*, out_dim]
        delta = Ax @ self.B.T

        if training:
            self._cached_input = x
            self._cached_Ax = Ax

        return delta * self.scaling

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Compute gradients for A, B and return gradient for input.

        Args:
            grad_output: Gradient of loss w.r.t. LoRA output [*, out_dim]

        Returns:
            Gradient of loss w.r.t. input x [*, in_dim]
        """
        assert self._cached_input is not None, "Must call forward() before backward()"
        x = self._cached_input
        Ax = self._cached_Ax

        # Scale the gradient
        grad_scaled = grad_output * self.scaling

        # Reshape for matmul if needed
        orig_shape = grad_scaled.shape
        if grad_scaled.ndim == 3:
            batch_seq = grad_scaled.shape[0] * grad_scaled.shape[1]
            grad_2d = grad_scaled.reshape(batch_seq, -1)
            Ax_2d = Ax.reshape(batch_seq, -1)
            x_2d = x.reshape(batch_seq, -1)
        else:
            grad_2d = grad_scaled
            Ax_2d = Ax
            x_2d = x

        # dB = grad_output^T @ Ax: [out_dim, S] @ [S, rank] -> [out_dim, rank]
        self.grad_B += grad_2d.T @ Ax_2d

        # d(Ax) = grad_output @ B: [S, out_dim] @ [out_dim, rank] -> [S, rank]
        d_Ax = grad_2d @ self.B

        # Apply dropout backward
        if self._dropout_mask is not None:
            mask_2d = self._dropout_mask.reshape(d_Ax.shape[0], -1) if self._dropout_mask.ndim == 3 else self._dropout_mask
            d_Ax = d_Ax * mask_2d

        # dA = d_Ax^T @ x: [rank, S] @ [S, in_dim] -> [rank, in_dim]
        self.grad_A += d_Ax.T @ x_2d

        # dx = d_Ax @ A: [S, rank] @ [rank, in_dim] -> [S, in_dim]
        dx = d_Ax @ self.A

        # Reshape back
        if grad_output.ndim == 3:
            dx = dx.reshape(orig_shape[0], orig_shape[1], self.in_dim)

        # Clear cache
        self._cached_input = None
        self._cached_Ax = None
        self._dropout_mask = None

        return dx

    def zero_grad(self) -> None:
        self.grad_A.fill(0.0)
        self.grad_B.fill(0.0)

    def get_delta_weight(self) -> np.ndarray:
        """Compute the full LoRA weight delta: (B @ A) * scaling.

        Returns:
            Weight delta [out_dim, in_dim]
        """
        return (self.B @ self.A) * self.scaling

    def state_dict(self) -> dict[str, np.ndarray]:
        return {"A": self.A.copy(), "B": self.B.copy()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.A = state["A"].astype(np.float32).copy()
        self.B = state["B"].astype(np.float32).copy()


class LoRAAdapter:
    """Collection of LoRA adapters for an entire model.

    Manages all LoRA modules across all layers, providing a unified
    interface for parameter access, gradient operations, and
    merge/unmerge with base weights.
    """

    def __init__(self, config: LoRAConfig, rng: Optional[np.random.Generator] = None):
        self.config = config
        self.rng = rng or np.random.default_rng(42)
        # Map: "layer_{i}.{module_name}" -> LoRALinear
        self.modules: dict[str, LoRALinear] = {}

    def add_module(
        self,
        name: str,
        in_dim: int,
        out_dim: int,
    ) -> LoRALinear:
        """Create and register a LoRA adapter for a named module.

        Args:
            name: Unique name, e.g. "layer_0.q_proj"
            in_dim: Input dimension of the base linear layer
            out_dim: Output dimension of the base linear layer

        Returns:
            The created LoRALinear instance
        """
        lora = LoRALinear(
            in_dim=in_dim,
            out_dim=out_dim,
            rank=self.config.rank,
            scaling=self.config.scaling,
            dropout=self.config.dropout,
            rng=self.rng,
        )
        self.modules[name] = lora
        return lora

    def get_module(self, name: str) -> Optional[LoRALinear]:
        return self.modules.get(name)

    @property
    def total_params(self) -> int:
        return sum(m.num_params for m in self.modules.values())

    @property
    def total_memory_bytes(self) -> int:
        return sum(m.memory_bytes for m in self.modules.values())

    def zero_grad(self) -> None:
        for m in self.modules.values():
            m.zero_grad()

    def param_groups(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Return (name, param, grad) for all LoRA parameters.

        Yields A and B parameters separately for each module.
        """
        groups = []
        for name, m in self.modules.items():
            groups.append((f"{name}.A", m.A, m.grad_A))
            groups.append((f"{name}.B", m.B, m.grad_B))
        return groups

    def state_dict(self) -> dict[str, dict[str, np.ndarray]]:
        return {name: m.state_dict() for name, m in self.modules.items()}

    def load_state_dict(self, state: dict[str, dict[str, np.ndarray]]) -> None:
        for name, module_state in state.items():
            if name in self.modules:
                self.modules[name].load_state_dict(module_state)
            else:
                raise KeyError(f"Unknown LoRA module: {name}")


def inject_lora(
    config: LoRAConfig,
    num_layers: int,
    dim: int,
    hidden_dim: int,
    num_experts: int = 0,
    expert_hidden_dim: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> LoRAAdapter:
    """Create a LoRA adapter for a Qwen3.5-style model.

    Injects LoRA into the specified target modules across all layers.
    For MoE models, LoRA is applied to the shared attention projections
    but NOT to individual expert FFN weights (too many parameters).

    Args:
        config: LoRA configuration
        num_layers: Number of transformer layers
        dim: Model hidden dimension
        hidden_dim: FFN hidden dimension (for non-MoE FFN layers)
        num_experts: Number of MoE experts (0 = dense model)
        expert_hidden_dim: Hidden dim per expert
        rng: Random number generator for reproducibility

    Returns:
        Configured LoRAAdapter with all modules registered
    """
    adapter = LoRAAdapter(config, rng=rng)
    target_modules = config.all_target_modules()

    for layer_idx in range(num_layers):
        prefix = f"layer_{layer_idx}"

        # Attention projections
        attn_projs = {
            "q_proj": (dim, dim),
            "k_proj": (dim, dim),
            "v_proj": (dim, dim),
            "o_proj": (dim, dim),
        }
        for proj_name, (in_d, out_d) in attn_projs.items():
            if proj_name in target_modules:
                adapter.add_module(f"{prefix}.{proj_name}", in_d, out_d)

        # FFN projections (only for dense layers or shared MoE router)
        if config.apply_to_ffn:
            ffn_hidden = expert_hidden_dim if num_experts > 0 else hidden_dim
            ffn_projs = {
                "gate_proj": (dim, ffn_hidden),
                "up_proj": (dim, ffn_hidden),
                "down_proj": (ffn_hidden, dim),
            }
            for proj_name, (in_d, out_d) in ffn_projs.items():
                if proj_name in target_modules:
                    adapter.add_module(f"{prefix}.{proj_name}", in_d, out_d)

    return adapter


def merge_lora(
    base_weights: dict[str, np.ndarray],
    adapter: LoRAAdapter,
) -> dict[str, np.ndarray]:
    """Merge LoRA deltas into base weights.

    Computes W' = W + B @ A * scaling for each adapted layer.
    Returns new weight dict; does not modify base_weights in place.

    Args:
        base_weights: Map of weight name -> weight array
        adapter: The LoRA adapter to merge

    Returns:
        New weight dict with LoRA merged in
    """
    merged = {}
    for name, weight in base_weights.items():
        lora = adapter.get_module(name)
        if lora is not None:
            merged[name] = weight + lora.get_delta_weight()
        else:
            merged[name] = weight
    return merged


def unmerge_lora(
    merged_weights: dict[str, np.ndarray],
    adapter: LoRAAdapter,
) -> dict[str, np.ndarray]:
    """Remove LoRA deltas from merged weights.

    Computes W = W' - B @ A * scaling for each adapted layer.

    Args:
        merged_weights: Weights that have LoRA merged in
        adapter: The LoRA adapter to unmerge

    Returns:
        Original base weights with LoRA removed
    """
    base = {}
    for name, weight in merged_weights.items():
        lora = adapter.get_module(name)
        if lora is not None:
            base[name] = weight - lora.get_delta_weight()
        else:
            base[name] = weight
    return base
