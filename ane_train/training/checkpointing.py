"""Checkpoint management for LoRA training on ANE.

Saves and loads:
- LoRA adapter weights (A and B matrices for all modules)
- Optimizer state (momentum, variance, step count)
- Training config and progress metadata
- Scheduler state

Checkpoints use numpy .npz format for LoRA weights (compact, fast)
and a JSON sidecar for metadata. This avoids depending on safetensors
or torch while keeping checkpoints portable.

Directory structure:
    checkpoints/
        checkpoint_step_1000/
            lora_weights.npz    # LoRA A/B matrices
            optimizer_state.npz # Adam m/v buffers
            metadata.json       # step, loss, config, etc.
        checkpoint_step_2000/
            ...
        best/                   # symlink to best by val loss
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CheckpointMetadata:
    """Metadata saved alongside each checkpoint."""
    step: int = 0
    epoch: int = 0
    global_tokens_seen: int = 0
    train_loss: float = float("inf")
    val_loss: float = float("inf")
    learning_rate: float = 0.0
    grad_norm: float = 0.0
    wall_time_seconds: float = 0.0
    tokens_per_second: float = 0.0
    ane_utilization: float = 0.0
    timestamp: str = ""
    config: dict[str, Any] = field(default_factory=dict)

    # Schedule state
    warmup_steps: int = 0
    total_steps: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> CheckpointMetadata:
        data = json.loads(text)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class CheckpointManager:
    """Manages saving, loading, and pruning of training checkpoints.

    Features:
    - Auto-save at configurable step intervals
    - Keep top-k checkpoints by validation loss
    - Atomic writes (write to temp, then rename)
    - Resume training from any checkpoint
    - Separate best-checkpoint tracking

    Usage:
        ckpt_mgr = CheckpointManager("./checkpoints", keep_top_k=3)

        # Save
        ckpt_mgr.save(
            step=1000,
            lora_adapter=adapter,
            optimizer=optimizer,
            metadata=metadata,
        )

        # Load
        adapter, optimizer_state, metadata = ckpt_mgr.load_latest()

        # Or load best
        adapter, optimizer_state, metadata = ckpt_mgr.load_best()
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        keep_top_k: int = 3,
        save_interval_steps: int = 500,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_top_k = keep_top_k
        self.save_interval_steps = save_interval_steps
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def should_save(self, step: int) -> bool:
        """Check if we should auto-save at this step."""
        return step > 0 and step % self.save_interval_steps == 0

    def save(
        self,
        step: int,
        lora_state: dict[str, dict[str, np.ndarray]],
        optimizer_state: Optional[dict] = None,
        metadata: Optional[CheckpointMetadata] = None,
    ) -> Path:
        """Save a checkpoint atomically.

        Args:
            step: Current training step
            lora_state: LoRA adapter state dict {module_name: {"A": arr, "B": arr}}
            optimizer_state: Optimizer state dict
            metadata: Training metadata

        Returns:
            Path to the saved checkpoint directory
        """
        ckpt_name = f"checkpoint_step_{step}"
        ckpt_dir = self.checkpoint_dir / ckpt_name
        tmp_dir = self.checkpoint_dir / f".tmp_{ckpt_name}"

        # Write to temp dir, then rename for atomicity
        tmp_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Save LoRA weights
            lora_arrays = {}
            for module_name, state in lora_state.items():
                for key, arr in state.items():
                    lora_arrays[f"{module_name}.{key}"] = arr
            np.savez(tmp_dir / "lora_weights.npz", **lora_arrays)

            # Save optimizer state
            if optimizer_state is not None:
                opt_arrays = {"step": np.array(optimizer_state.get("step", 0))}
                for name, s in optimizer_state.get("state", {}).items():
                    opt_arrays[f"state.{name}.m"] = s["m"]
                    opt_arrays[f"state.{name}.v"] = s["v"]
                # Save config as JSON string in a separate file
                opt_config = optimizer_state.get("config", {})
                with open(tmp_dir / "optimizer_config.json", "w") as f:
                    json.dump(opt_config, f, indent=2)
                np.savez(tmp_dir / "optimizer_state.npz", **opt_arrays)

            # Save metadata
            if metadata is None:
                metadata = CheckpointMetadata(step=step)
            metadata.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(tmp_dir / "metadata.json", "w") as f:
                f.write(metadata.to_json())

            # Atomic rename
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            tmp_dir.rename(ckpt_dir)

            logger.info(f"Saved checkpoint at step {step}: {ckpt_dir}")

            # Update best symlink if this is the best val loss
            self._update_best(ckpt_dir, metadata)

            # Prune old checkpoints
            self._prune_checkpoints()

            return ckpt_dir

        except Exception:
            # Clean up temp dir on failure
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            raise

    def load(
        self,
        checkpoint_path: str | Path,
    ) -> tuple[dict[str, dict[str, np.ndarray]], Optional[dict], CheckpointMetadata]:
        """Load a specific checkpoint.

        Args:
            checkpoint_path: Path to checkpoint directory

        Returns:
            (lora_state, optimizer_state, metadata)
        """
        ckpt_dir = Path(checkpoint_path)
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_dir}")

        # Load LoRA weights
        lora_path = ckpt_dir / "lora_weights.npz"
        lora_state: dict[str, dict[str, np.ndarray]] = {}
        if lora_path.exists():
            with np.load(lora_path) as data:
                for key in data.files:
                    # key format: "module_name.A" or "module_name.B"
                    parts = key.rsplit(".", 1)
                    if len(parts) == 2:
                        module_name, param_key = parts
                        if module_name not in lora_state:
                            lora_state[module_name] = {}
                        lora_state[module_name][param_key] = data[key]

        # Load optimizer state
        optimizer_state = None
        opt_path = ckpt_dir / "optimizer_state.npz"
        if opt_path.exists():
            optimizer_state = {"state": {}}
            with np.load(opt_path) as data:
                if "step" in data.files:
                    optimizer_state["step"] = int(data["step"])
                for key in data.files:
                    if key.startswith("state.") and key.endswith(".m"):
                        name = key[6:-2]  # strip "state." and ".m"
                        if name not in optimizer_state["state"]:
                            optimizer_state["state"][name] = {}
                        optimizer_state["state"][name]["m"] = data[key]
                    elif key.startswith("state.") and key.endswith(".v"):
                        name = key[6:-2]
                        if name not in optimizer_state["state"]:
                            optimizer_state["state"][name] = {}
                        optimizer_state["state"][name]["v"] = data[key]

            # Load optimizer config
            opt_config_path = ckpt_dir / "optimizer_config.json"
            if opt_config_path.exists():
                with open(opt_config_path) as f:
                    optimizer_state["config"] = json.load(f)

        # Load metadata
        meta_path = ckpt_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = CheckpointMetadata.from_json(f.read())
        else:
            metadata = CheckpointMetadata()

        logger.info(
            f"Loaded checkpoint: step={metadata.step}, "
            f"train_loss={metadata.train_loss:.4f}, "
            f"val_loss={metadata.val_loss:.4f}"
        )
        return lora_state, optimizer_state, metadata

    def load_latest(
        self,
    ) -> Optional[tuple[dict[str, dict[str, np.ndarray]], Optional[dict], CheckpointMetadata]]:
        """Load the most recent checkpoint by step number.

        Returns:
            (lora_state, optimizer_state, metadata) or None if no checkpoints exist
        """
        checkpoints = self._list_checkpoints()
        if not checkpoints:
            return None
        latest = checkpoints[-1]  # sorted by step ascending
        return self.load(latest[1])

    def load_best(
        self,
    ) -> Optional[tuple[dict[str, dict[str, np.ndarray]], Optional[dict], CheckpointMetadata]]:
        """Load the best checkpoint by validation loss.

        Returns:
            (lora_state, optimizer_state, metadata) or None if no checkpoints exist
        """
        best_link = self.checkpoint_dir / "best"
        if best_link.exists():
            return self.load(best_link.resolve())

        # Fallback: scan all checkpoints for best val_loss
        checkpoints = self._list_checkpoints()
        if not checkpoints:
            return None

        best_step = None
        best_loss = float("inf")
        best_path = None
        for step, path in checkpoints:
            meta_path = path / "metadata.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = CheckpointMetadata.from_json(f.read())
                if meta.val_loss < best_loss:
                    best_loss = meta.val_loss
                    best_step = step
                    best_path = path

        if best_path is not None:
            return self.load(best_path)
        return None

    def _list_checkpoints(self) -> list[tuple[int, Path]]:
        """List all checkpoints sorted by step number ascending.

        Returns:
            List of (step, path) tuples
        """
        checkpoints = []
        for entry in self.checkpoint_dir.iterdir():
            if entry.is_dir() and entry.name.startswith("checkpoint_step_"):
                try:
                    step = int(entry.name.split("_")[-1])
                    checkpoints.append((step, entry))
                except ValueError:
                    continue
        checkpoints.sort(key=lambda x: x[0])
        return checkpoints

    def _update_best(self, ckpt_dir: Path, metadata: CheckpointMetadata) -> None:
        """Update the 'best' symlink if this checkpoint has the best val loss."""
        best_link = self.checkpoint_dir / "best"

        current_best_loss = float("inf")
        if best_link.exists():
            meta_path = best_link.resolve() / "metadata.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    best_meta = CheckpointMetadata.from_json(f.read())
                current_best_loss = best_meta.val_loss

        if metadata.val_loss < current_best_loss:
            if best_link.is_symlink() or best_link.exists():
                best_link.unlink()
            best_link.symlink_to(ckpt_dir.resolve())
            logger.info(f"New best checkpoint: val_loss={metadata.val_loss:.4f}")

    def _prune_checkpoints(self) -> None:
        """Keep only top-k checkpoints by validation loss, plus the latest."""
        checkpoints = self._list_checkpoints()
        if len(checkpoints) <= self.keep_top_k:
            return

        # Always keep the latest checkpoint
        latest_step = checkpoints[-1][0]

        # Score all checkpoints by val_loss
        scored = []
        for step, path in checkpoints:
            meta_path = path / "metadata.json"
            val_loss = float("inf")
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = CheckpointMetadata.from_json(f.read())
                val_loss = meta.val_loss
            scored.append((val_loss, step, path))

        # Sort by val_loss (best first)
        scored.sort(key=lambda x: x[0])

        # Keep top-k by val_loss plus latest
        keep_steps = set()
        for _, step, _ in scored[: self.keep_top_k]:
            keep_steps.add(step)
        keep_steps.add(latest_step)

        # Remove the rest
        for step, path in checkpoints:
            if step not in keep_steps:
                logger.info(f"Pruning checkpoint: step {step}")
                shutil.rmtree(path)

    def get_resume_info(self) -> Optional[dict]:
        """Get info needed to resume training.

        Returns:
            Dict with "step", "path" or None if no checkpoints
        """
        result = self.load_latest()
        if result is None:
            return None
        _, _, metadata = result
        latest = self._list_checkpoints()[-1]
        return {
            "step": metadata.step,
            "path": str(latest[1]),
            "train_loss": metadata.train_loss,
            "val_loss": metadata.val_loss,
        }
