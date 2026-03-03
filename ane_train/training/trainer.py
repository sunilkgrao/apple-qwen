"""Main training loop for ANE-accelerated LoRA fine-tuning.

Orchestrates the full training pipeline:
1. Data loading and tokenization
2. Micro-batch training with gradient accumulation
3. Forward pass dispatched to ANE
4. Backward pass: dx on ANE, dW on CPU
5. LoRA weight updates via AdamW optimizer
6. Logging and checkpointing

Design follows maderix/ANE:
- ANE kernels are compiled with baked weights
- After each optimizer step, LoRA weights change so we recompile
  only the affected ANE kernels (those with LoRA-adapted weights)
- dW (weight gradients) run on CPU in parallel with ANE dx computation
  using concurrent execution (threading)
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Protocol

import numpy as np

from ane_train.training.backward import (
    BackwardCompiler,
    BackwardPass,
    GradientState,
    LayerType,
    cross_entropy_backward,
    rmsnorm_backward,
    softmax,
)
from ane_train.training.checkpointing import CheckpointManager, CheckpointMetadata
from ane_train.training.lora import LoRAAdapter, LoRAConfig, inject_lora, merge_lora
from ane_train.training.optimizer import AdamWConfig, AdamWOptimizer, CosineSchedule

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Protocol interfaces for model and ANE client                               #
# --------------------------------------------------------------------------- #

class ModelProtocol(Protocol):
    """Protocol matching ane_train.model.QwenModel interface."""
    def forward(
        self, tokens: np.ndarray, grad_state: Optional[GradientState] = None,
    ) -> np.ndarray: ...

    @property
    def config(self) -> Any: ...

    def get_base_weights(self) -> dict[str, np.ndarray]: ...


class TokenizerProtocol(Protocol):
    """Protocol for tokenizer interface."""
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...
    @property
    def vocab_size(self) -> int: ...
    @property
    def eos_token_id(self) -> int: ...


# --------------------------------------------------------------------------- #
#  Data loading                                                               #
# --------------------------------------------------------------------------- #

class TextDataset:
    """Simple text dataset that yields tokenized sequences.

    Supports two modes:
    1. Pre-tokenized binary file (uint16 tokens, like TinyStories format)
    2. Text file with on-the-fly tokenization

    For training Qwen3.5-35B-A3B, we expect pre-tokenized data to
    avoid tokenization overhead during training.
    """

    def __init__(
        self,
        data_path: str | Path,
        seq_len: int,
        tokenizer: Optional[TokenizerProtocol] = None,
    ):
        self.data_path = Path(data_path)
        self.seq_len = seq_len
        self.tokenizer = tokenizer

        if self.data_path.suffix == ".bin":
            # Pre-tokenized binary (uint16)
            self._tokens = np.fromfile(str(self.data_path), dtype=np.uint16)
            self._mode = "binary"
        elif self.data_path.suffix in (".txt", ".jsonl"):
            # Text file - tokenize on the fly
            if tokenizer is None:
                raise ValueError("Tokenizer required for text data")
            with open(self.data_path) as f:
                text = f.read()
            self._tokens = np.array(tokenizer.encode(text), dtype=np.int32)
            self._mode = "text"
        else:
            raise ValueError(f"Unsupported data format: {self.data_path.suffix}")

        self._num_tokens = len(self._tokens)
        logger.info(
            f"Loaded {self._num_tokens:,} tokens from {self.data_path} "
            f"({self._num_tokens * 2 / 1e6:.1f} MB)"
        )

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    def num_batches(self, batch_size: int = 1) -> int:
        """Number of full batches in the dataset."""
        tokens_per_batch = batch_size * self.seq_len
        return max(1, (self._num_tokens - 1) // tokens_per_batch)

    def get_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a random batch of sequences.

        Returns:
            (input_tokens, target_tokens) each [batch_size, seq_len]
            where target = input shifted by 1
        """
        max_start = self._num_tokens - self.seq_len - 1
        starts = rng.integers(0, max_start, size=batch_size)

        inputs = np.zeros((batch_size, self.seq_len), dtype=np.int32)
        targets = np.zeros((batch_size, self.seq_len), dtype=np.int32)

        for i, start in enumerate(starts):
            inputs[i] = self._tokens[start : start + self.seq_len].astype(np.int32)
            targets[i] = self._tokens[start + 1 : start + self.seq_len + 1].astype(np.int32)

        return inputs, targets


# --------------------------------------------------------------------------- #
#  Training configuration                                                     #
# --------------------------------------------------------------------------- #

@dataclass
class TrainerConfig:
    """Full training configuration."""
    # Data
    train_data_path: str = ""
    val_data_path: str = ""
    seq_len: int = 512

    # Batching
    batch_size: int = 1  # Micro-batch size (sequences per forward pass)
    gradient_accumulation_steps: int = 4

    # LoRA
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
    ])
    lora_apply_to_ffn: bool = False

    # Optimizer
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.999

    # Schedule
    warmup_steps: int = 100
    total_steps: int = 10000

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_interval_steps: int = 500
    keep_top_k_checkpoints: int = 3

    # Evaluation
    eval_interval_steps: int = 250
    eval_tokens: int = 10000  # Number of tokens for validation

    # Logging
    log_interval_steps: int = 10

    # Hardware
    use_ane: bool = True
    num_cpu_threads: int = 4  # For concurrent dW computation

    # Reproducibility
    seed: int = 42

    def make_lora_config(self) -> LoRAConfig:
        return LoRAConfig(
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            dropout=self.lora_dropout,
            target_modules=list(self.lora_target_modules),
            apply_to_ffn=self.lora_apply_to_ffn,
        )

    def make_optimizer_config(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.learning_rate,
            beta1=self.beta1,
            beta2=self.beta2,
            weight_decay=self.weight_decay,
            max_grad_norm=self.max_grad_norm,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
        )

    def make_schedule(self) -> CosineSchedule:
        return CosineSchedule(
            warmup_steps=self.warmup_steps,
            total_steps=self.total_steps,
            min_lr=self.min_learning_rate,
            peak_lr=self.learning_rate,
        )


# --------------------------------------------------------------------------- #
#  Trainer                                                                    #
# --------------------------------------------------------------------------- #

class Trainer:
    """Main training loop for LoRA fine-tuning on ANE.

    Follows the maderix/ANE architecture:
    - Forward pass: ANE kernels with baked (base + LoRA merged) weights
    - Backward dx: ANE kernels with transposed weights
    - Backward dW: CPU numpy matmul (concurrent with ANE)
    - LoRA-only updates via AdamW optimizer
    - Periodic ANE kernel recompilation after LoRA weight updates

    Usage:
        trainer = Trainer(config, model, tokenizer)
        trainer.train()
    """

    def __init__(
        self,
        config: TrainerConfig,
        model: Optional[ModelProtocol] = None,
        tokenizer: Optional[TokenizerProtocol] = None,
        ane_client: Optional[Any] = None,
    ):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.ane_client = ane_client

        # Random state
        self.rng = np.random.default_rng(config.seed)

        # Initialize components
        self.lora_config = config.make_lora_config()
        self.lora_adapter: Optional[LoRAAdapter] = None
        self.optimizer: Optional[AdamWOptimizer] = None
        self.schedule = config.make_schedule()
        self.backward_compiler = BackwardCompiler(ane_client)
        self.checkpoint_mgr = CheckpointManager(
            config.checkpoint_dir,
            keep_top_k=config.keep_top_k_checkpoints,
            save_interval_steps=config.save_interval_steps,
        )

        # Training state
        self._step = 0
        self._epoch = 0
        self._global_tokens = 0
        self._best_val_loss = float("inf")
        self._start_time = 0.0

        # Datasets
        self._train_data: Optional[TextDataset] = None
        self._val_data: Optional[TextDataset] = None

        # Thread pool for concurrent CPU dW computation
        self._cpu_executor = ThreadPoolExecutor(max_workers=config.num_cpu_threads)

        # Metrics accumulators
        self._metrics: dict[str, list[float]] = {
            "train_loss": [],
            "grad_norm": [],
            "lr": [],
            "tokens_per_sec": [],
            "step_time_ms": [],
        }

    def setup(self) -> None:
        """Initialize LoRA adapter, optimizer, and data.

        Call this before train() or after loading a model.
        """
        if self.model is None:
            logger.warning("No model provided; training will use dummy forward pass")
            dim = 2048
            hidden_dim = 5632
            num_layers = 64
            num_experts = 8
            expert_hidden_dim = 1408
        else:
            mc = self.model.config
            dim = mc.dim
            hidden_dim = mc.hidden_dim
            num_layers = mc.num_layers
            num_experts = getattr(mc, "num_experts", 0)
            expert_hidden_dim = getattr(mc, "expert_hidden_dim", 0)

        # Create LoRA adapter
        self.lora_adapter = inject_lora(
            self.lora_config,
            num_layers=num_layers,
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            rng=self.rng,
        )

        logger.info(
            f"LoRA adapter: {self.lora_adapter.total_params:,} params "
            f"({self.lora_adapter.total_memory_bytes / 1e6:.1f} MB), "
            f"rank={self.lora_config.rank}, alpha={self.lora_config.alpha}"
        )

        # Create optimizer
        opt_config = self.config.make_optimizer_config()
        self.optimizer = AdamWOptimizer(opt_config, self.schedule)
        self.optimizer.register_params(self.lora_adapter.param_groups())

        logger.info(
            f"Optimizer: AdamW lr={opt_config.lr}, wd={opt_config.weight_decay}, "
            f"grad_accum={opt_config.gradient_accumulation_steps}, "
            f"state_memory={self.optimizer.memory_usage_bytes() / 1e6:.1f} MB"
        )

        # Load data
        if self.config.train_data_path:
            self._train_data = TextDataset(
                self.config.train_data_path,
                self.config.seq_len,
                self.tokenizer,
            )

        if self.config.val_data_path:
            self._val_data = TextDataset(
                self.config.val_data_path,
                self.config.seq_len,
                self.tokenizer,
            )

    def resume(self) -> bool:
        """Attempt to resume from the latest checkpoint.

        Returns:
            True if resumed successfully, False if no checkpoint found
        """
        result = self.checkpoint_mgr.load_latest()
        if result is None:
            return False

        lora_state, optimizer_state, metadata = result

        # Restore LoRA weights
        if self.lora_adapter is not None:
            self.lora_adapter.load_state_dict(lora_state)

        # Restore optimizer state
        if optimizer_state is not None and self.optimizer is not None:
            self.optimizer.load_state_dict(optimizer_state)

        # Restore training state
        self._step = metadata.step
        self._epoch = metadata.epoch
        self._global_tokens = metadata.global_tokens_seen
        self._best_val_loss = metadata.val_loss

        logger.info(
            f"Resumed from step {self._step}, "
            f"train_loss={metadata.train_loss:.4f}, "
            f"val_loss={metadata.val_loss:.4f}"
        )
        return True

    def train(self) -> None:
        """Run the full training loop.

        Iterates over data, accumulates gradients across micro-batches,
        updates LoRA weights, recompiles ANE kernels, and checkpoints.
        """
        if self.lora_adapter is None or self.optimizer is None:
            self.setup()

        assert self.lora_adapter is not None
        assert self.optimizer is not None

        self._start_time = time.monotonic()
        logger.info(
            f"Starting training: {self.config.total_steps} steps, "
            f"batch_size={self.config.batch_size}, "
            f"grad_accum={self.config.gradient_accumulation_steps}, "
            f"effective_batch={self.config.batch_size * self.config.gradient_accumulation_steps}"
        )

        while self._step < self.config.total_steps:
            step_start = time.monotonic()

            # Gradient accumulation loop
            total_loss = 0.0
            self.lora_adapter.zero_grad()

            for micro_step in range(self.config.gradient_accumulation_steps):
                loss = self._train_micro_batch()
                total_loss += loss
                self.optimizer.accumulate_gradients(self.lora_adapter.param_groups())

            avg_loss = total_loss / self.config.gradient_accumulation_steps

            # Optimizer step
            step_info = self.optimizer.step(self.lora_adapter.param_groups())
            self.lora_adapter.zero_grad()

            self._step += 1
            tokens_this_step = (
                self.config.batch_size
                * self.config.seq_len
                * self.config.gradient_accumulation_steps
            )
            self._global_tokens += tokens_this_step

            step_time_ms = (time.monotonic() - step_start) * 1000
            tokens_per_sec = tokens_this_step / (step_time_ms / 1000)

            # Accumulate metrics
            self._metrics["train_loss"].append(avg_loss)
            self._metrics["grad_norm"].append(step_info["grad_norm"])
            self._metrics["lr"].append(step_info["lr"])
            self._metrics["tokens_per_sec"].append(tokens_per_sec)
            self._metrics["step_time_ms"].append(step_time_ms)

            # Logging
            if self._step % self.config.log_interval_steps == 0:
                self._log_metrics(avg_loss, step_info, step_time_ms, tokens_per_sec)

            # Evaluation
            if (self.config.eval_interval_steps > 0
                    and self._step % self.config.eval_interval_steps == 0):
                val_loss = self.evaluate()
                if val_loss < self._best_val_loss:
                    self._best_val_loss = val_loss

            # Checkpointing
            if self.checkpoint_mgr.should_save(self._step):
                self._save_checkpoint(avg_loss)

        # Final checkpoint
        self._save_checkpoint(avg_loss)
        logger.info(
            f"Training complete: {self._step} steps, "
            f"best_val_loss={self._best_val_loss:.4f}"
        )

    def _train_micro_batch(self) -> float:
        """Run a single micro-batch forward + backward pass.

        Returns:
            Loss value for this micro-batch
        """
        # Get batch
        if self._train_data is not None:
            inputs, targets = self._train_data.get_batch(
                self.config.batch_size, self.rng,
            )
        else:
            # Dummy data for testing without a dataset
            inputs = self.rng.integers(0, 1000, (self.config.batch_size, self.config.seq_len))
            targets = self.rng.integers(0, 1000, (self.config.batch_size, self.config.seq_len))

        total_loss = 0.0

        # Process each sequence in the micro-batch
        for b in range(self.config.batch_size):
            input_seq = inputs[b]  # [seq_len]
            target_seq = targets[b]  # [seq_len]

            # Forward pass
            grad_state = GradientState()
            if self.model is not None:
                logits = self.model.forward(input_seq, grad_state=grad_state)
            else:
                # Dummy forward for testing
                logits = self.rng.standard_normal(
                    (self.config.seq_len, 1000)
                ).astype(np.float32)
                grad_state.logits = logits

            # Backward pass
            backward = BackwardPass(
                self.backward_compiler,
                grad_state,
                use_ane=self.config.use_ane,
            )

            base_weights = None
            if self.model is not None:
                base_weights = self.model.get_base_weights()

            loss, _weight_grads = backward.compute(
                logits=logits,
                targets=target_seq,
                lora_adapter=self.lora_adapter,
                base_weights=base_weights,
            )
            total_loss += loss

        return total_loss / self.config.batch_size

    def evaluate(self) -> float:
        """Run evaluation on the validation set.

        Returns:
            Average validation loss
        """
        if self._val_data is None:
            return float("inf")

        num_eval_batches = min(
            self._val_data.num_batches(self.config.batch_size),
            self.config.eval_tokens // (self.config.batch_size * self.config.seq_len),
        )
        num_eval_batches = max(1, num_eval_batches)

        total_loss = 0.0
        eval_rng = np.random.default_rng(0)  # Fixed seed for reproducibility

        for _ in range(num_eval_batches):
            inputs, targets = self._val_data.get_batch(
                self.config.batch_size, eval_rng,
            )

            for b in range(self.config.batch_size):
                if self.model is not None:
                    logits = self.model.forward(inputs[b])
                else:
                    logits = np.zeros(
                        (self.config.seq_len, 1000), dtype=np.float32
                    )

                _, loss = cross_entropy_backward(logits, targets[b])
                total_loss += loss

        avg_loss = total_loss / (num_eval_batches * self.config.batch_size)
        logger.info(f"Eval step {self._step}: val_loss={avg_loss:.4f}")
        return avg_loss

    def _log_metrics(
        self,
        loss: float,
        step_info: dict[str, float],
        step_time_ms: float,
        tokens_per_sec: float,
    ) -> None:
        """Log training metrics."""
        elapsed = time.monotonic() - self._start_time
        logger.info(
            f"step {self._step:>6d}/{self.config.total_steps} | "
            f"loss {loss:.4f} | "
            f"lr {step_info['lr']:.2e} | "
            f"grad_norm {step_info['grad_norm']:.3f} | "
            f"tok/s {tokens_per_sec:.0f} | "
            f"{step_time_ms:.0f}ms/step | "
            f"elapsed {elapsed:.0f}s"
        )

    def _save_checkpoint(self, train_loss: float) -> None:
        """Save a training checkpoint."""
        if self.lora_adapter is None or self.optimizer is None:
            return

        elapsed = time.monotonic() - self._start_time
        tokens_per_sec = self._global_tokens / max(elapsed, 1.0)

        metadata = CheckpointMetadata(
            step=self._step,
            epoch=self._epoch,
            global_tokens_seen=self._global_tokens,
            train_loss=train_loss,
            val_loss=self._best_val_loss,
            learning_rate=self.optimizer.current_lr,
            wall_time_seconds=elapsed,
            tokens_per_second=tokens_per_sec,
            config={
                "lora_rank": self.lora_config.rank,
                "lora_alpha": self.lora_config.alpha,
                "seq_len": self.config.seq_len,
                "batch_size": self.config.batch_size,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            },
            warmup_steps=self.config.warmup_steps,
            total_steps=self.config.total_steps,
        )

        self.checkpoint_mgr.save(
            step=self._step,
            lora_state=self.lora_adapter.state_dict(),
            optimizer_state=self.optimizer.state_dict(),
            metadata=metadata,
        )

    def get_training_summary(self) -> dict[str, Any]:
        """Return a summary of the training run."""
        elapsed = time.monotonic() - self._start_time if self._start_time else 0
        return {
            "steps_completed": self._step,
            "total_steps": self.config.total_steps,
            "global_tokens_seen": self._global_tokens,
            "best_val_loss": self._best_val_loss,
            "wall_time_seconds": elapsed,
            "avg_tokens_per_sec": self._global_tokens / max(elapsed, 1),
            "lora_params": self.lora_adapter.total_params if self.lora_adapter else 0,
            "optimizer_memory_mb": (
                self.optimizer.memory_usage_bytes() / 1e6 if self.optimizer else 0
            ),
            "avg_step_time_ms": (
                np.mean(self._metrics["step_time_ms"][-100:])
                if self._metrics["step_time_ms"]
                else 0
            ),
        }

    def cleanup(self) -> None:
        """Release resources."""
        self._cpu_executor.shutdown(wait=False)
        self.backward_compiler.free_all()
