"""Training pipeline for ANE-accelerated LoRA fine-tuning.

Provides LoRA adapters, backward pass compilation for ANE,
AdamW optimizer with gradient accumulation, and checkpoint management.

Key design from maderix/ANE:
- Input gradients (dx) computed on ANE via compiled MIL graphs
- Weight gradients (dW) computed on CPU via numpy/Accelerate
- Weights baked into ANE programs; recompiled when LoRA weights update
"""

from ane_train.training.lora import (
    LoRAConfig,
    LoRALinear,
    LoRAAdapter,
    inject_lora,
    merge_lora,
    unmerge_lora,
)
from ane_train.training.backward import (
    BackwardCompiler,
    BackwardPass,
    GradientState,
)
from ane_train.training.optimizer import (
    AdamWConfig,
    AdamWOptimizer,
    CosineSchedule,
)
from ane_train.training.trainer import (
    TrainerConfig,
    Trainer,
)
from ane_train.training.checkpointing import (
    CheckpointManager,
    CheckpointMetadata,
)

__all__ = [
    "LoRAConfig",
    "LoRALinear",
    "LoRAAdapter",
    "inject_lora",
    "merge_lora",
    "unmerge_lora",
    "BackwardCompiler",
    "BackwardPass",
    "GradientState",
    "AdamWConfig",
    "AdamWOptimizer",
    "CosineSchedule",
    "TrainerConfig",
    "Trainer",
    "CheckpointManager",
    "CheckpointMetadata",
]
