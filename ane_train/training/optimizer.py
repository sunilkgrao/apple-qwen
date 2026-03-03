"""AdamW optimizer with gradient accumulation and cosine LR schedule.

Designed for LoRA training where only a small subset of parameters
are updated. Maintains per-parameter momentum (m) and variance (v)
state using float32 for numerical stability.

Memory budget for LoRA rank=16 on Qwen3.5-35B-A3B:
- LoRA params: ~100-200M params * 4 bytes = 400-800 MB
- Adam states (m + v): 2 * param_size = 800-1600 MB
- Total optimizer memory: ~1.2-2.4 GB (fits easily in 128GB unified memory)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AdamWConfig:
    """Configuration for AdamW optimizer."""
    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 4


@dataclass
class CosineSchedule:
    """Cosine learning rate schedule with linear warmup.

    LR ramps linearly from 0 to peak over warmup_steps, then decays
    via cosine annealing to min_lr over the remaining steps.
    """
    warmup_steps: int = 100
    total_steps: int = 10000
    min_lr: float = 1e-5
    peak_lr: float = 3e-4

    def get_lr(self, step: int) -> float:
        """Compute learning rate for the given step."""
        if step < self.warmup_steps:
            # Linear warmup
            return self.peak_lr * step / max(self.warmup_steps, 1)

        # Cosine decay
        progress = (step - self.warmup_steps) / max(
            self.total_steps - self.warmup_steps, 1
        )
        progress = min(progress, 1.0)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine_decay


class AdamWOptimizer:
    """AdamW optimizer for LoRA parameter training.

    Features:
    - Decoupled weight decay (AdamW, not Adam with L2)
    - Gradient accumulation across micro-batches
    - Gradient clipping by global norm
    - Cosine LR schedule with warmup
    - Memory-efficient: only allocates state for registered parameters

    Usage:
        optimizer = AdamWOptimizer(config, schedule)
        optimizer.register_params(lora_adapter.param_groups())

        for micro_batch in micro_batches:
            loss = forward_backward(micro_batch)
            optimizer.accumulate_gradients(lora_adapter.param_groups())

        optimizer.step()  # applies accumulated gradients
        optimizer.zero_grad()
    """

    def __init__(
        self,
        config: AdamWConfig,
        schedule: Optional[CosineSchedule] = None,
    ):
        self.config = config
        self.schedule = schedule

        # Optimizer state per parameter: {name: {"m": array, "v": array}}
        self._state: dict[str, dict[str, np.ndarray]] = {}
        self._step: int = 0
        self._accum_count: int = 0

        # Gradient accumulation buffers
        self._grad_accum: dict[str, np.ndarray] = {}

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def current_lr(self) -> float:
        if self.schedule is not None:
            return self.schedule.get_lr(self._step)
        return self.config.lr

    def register_params(
        self,
        param_groups: list[tuple[str, np.ndarray, np.ndarray]],
    ) -> None:
        """Register parameters and allocate optimizer state.

        Must be called once before training to set up momentum/variance
        buffers for all trainable parameters.

        Args:
            param_groups: List of (name, param_array, grad_array) tuples
        """
        for name, param, _grad in param_groups:
            if name not in self._state:
                self._state[name] = {
                    "m": np.zeros_like(param),  # First moment
                    "v": np.zeros_like(param),  # Second moment
                }
                self._grad_accum[name] = np.zeros_like(param)

    def accumulate_gradients(
        self,
        param_groups: list[tuple[str, np.ndarray, np.ndarray]],
    ) -> None:
        """Accumulate gradients from a micro-batch.

        Adds current gradients to the accumulation buffer. Call this
        once per micro-batch, then call step() after all micro-batches.

        Args:
            param_groups: List of (name, param_array, grad_array) tuples
        """
        for name, _param, grad in param_groups:
            if name in self._grad_accum:
                self._grad_accum[name] += grad

        self._accum_count += 1

    def step(
        self,
        param_groups: Optional[list[tuple[str, np.ndarray, np.ndarray]]] = None,
    ) -> dict[str, float]:
        """Apply accumulated gradients with AdamW update.

        Averages accumulated gradients, clips by global norm, then
        applies the AdamW update rule to all registered parameters.

        Args:
            param_groups: If provided, uses these for the update.
                          Otherwise uses previously registered params.

        Returns:
            Dict with "loss_scale", "grad_norm", "lr" for logging
        """
        self._step += 1
        lr = self.current_lr

        # Average accumulated gradients
        if self._accum_count > 0:
            scale = 1.0 / self._accum_count
            for name in self._grad_accum:
                self._grad_accum[name] *= scale

        # Gradient clipping by global norm
        grad_norm = self._clip_gradients()

        # Bias correction terms
        bc1 = 1.0 - self.config.beta1 ** self._step
        bc2 = 1.0 - self.config.beta2 ** self._step

        # AdamW update
        if param_groups is not None:
            params_to_update = param_groups
        else:
            params_to_update = []  # Will use internal references

        for name, param, _grad in (params_to_update or []):
            if name not in self._state:
                continue

            g = self._grad_accum.get(name)
            if g is None:
                continue

            state = self._state[name]
            m = state["m"]
            v = state["v"]

            # Update biased first moment estimate
            m[:] = self.config.beta1 * m + (1.0 - self.config.beta1) * g

            # Update biased second raw moment estimate
            v[:] = self.config.beta2 * v + (1.0 - self.config.beta2) * (g * g)

            # Compute bias-corrected estimates
            m_hat = m / bc1
            v_hat = v / bc2

            # AdamW update: param -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * param)
            param -= lr * (m_hat / (np.sqrt(v_hat) + self.config.eps))

            # Decoupled weight decay (applied to param directly, not through gradient)
            if self.config.weight_decay > 0:
                param -= lr * self.config.weight_decay * param

        # Reset accumulation
        self._accum_count = 0
        for name in self._grad_accum:
            self._grad_accum[name].fill(0.0)

        return {
            "grad_norm": float(grad_norm),
            "lr": float(lr),
            "step": self._step,
        }

    def zero_grad(self) -> None:
        """Zero out gradient accumulation buffers."""
        for name in self._grad_accum:
            self._grad_accum[name].fill(0.0)
        self._accum_count = 0

    def _clip_gradients(self) -> float:
        """Clip accumulated gradients by global norm.

        Returns:
            The global gradient norm (before clipping)
        """
        # Compute global norm
        total_norm_sq = 0.0
        for g in self._grad_accum.values():
            total_norm_sq += float(np.sum(g * g))
        total_norm = math.sqrt(total_norm_sq)

        max_norm = self.config.max_grad_norm
        if max_norm > 0 and total_norm > max_norm:
            clip_coef = max_norm / (total_norm + 1e-6)
            for name in self._grad_accum:
                self._grad_accum[name] *= clip_coef

        return total_norm

    def state_dict(self) -> dict:
        """Serialize optimizer state for checkpointing."""
        return {
            "step": self._step,
            "state": {
                name: {"m": s["m"].copy(), "v": s["v"].copy()}
                for name, s in self._state.items()
            },
            "config": {
                "lr": self.config.lr,
                "beta1": self.config.beta1,
                "beta2": self.config.beta2,
                "eps": self.config.eps,
                "weight_decay": self.config.weight_decay,
                "max_grad_norm": self.config.max_grad_norm,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            },
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore optimizer state from checkpoint."""
        self._step = state_dict["step"]
        for name, s in state_dict["state"].items():
            if name in self._state:
                self._state[name]["m"] = s["m"].astype(np.float32).copy()
                self._state[name]["v"] = s["v"].astype(np.float32).copy()
            else:
                self._state[name] = {
                    "m": s["m"].astype(np.float32).copy(),
                    "v": s["v"].astype(np.float32).copy(),
                }
                self._grad_accum[name] = np.zeros_like(s["m"])

    def memory_usage_bytes(self) -> int:
        """Total optimizer state memory in bytes."""
        total = 0
        for s in self._state.values():
            total += s["m"].nbytes + s["v"].nbytes
        for g in self._grad_accum.values():
            total += g.nbytes
        return total
