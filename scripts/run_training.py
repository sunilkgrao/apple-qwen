#!/usr/bin/env python3
"""Training CLI for LoRA fine-tuning Qwen3.5-35B-A3B on ANE.

Usage:
    python scripts/run_training.py \
        --model-dir models/Qwen3.5-35B-A3B \
        --dataset data/train.jsonl \
        --output-dir checkpoints/run1

    # Resume from checkpoint
    python scripts/run_training.py \
        --model-dir models/Qwen3.5-35B-A3B \
        --dataset data/train.jsonl \
        --output-dir checkpoints/run1 \
        --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune Qwen3.5-35B-A3B on Apple Neural Engine"
    )

    # Model and data
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to base model directory",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to training dataset (JSONL format)",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints",
        help="Output directory for checkpoints (default: checkpoints)",
    )

    # LoRA parameters
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank (default: 16)",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=32.0,
        help="LoRA alpha (default: 32.0)",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.0,
        help="LoRA dropout (default: 0.0)",
    )
    parser.add_argument(
        "--lora-targets",
        nargs="*",
        default=["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        help="Modules to apply LoRA to",
    )

    # Training hyperparameters
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Peak learning rate (default: 2e-4)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay (default: 0.01)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size (default: 1)",
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=8,
        help="Gradient accumulation steps (default: 8)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Maximum sequence length (default: 2048)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Learning rate warmup steps (default: 100)",
    )

    # Runtime
    parser.add_argument(
        "--no-ane",
        action="store_true",
        help="Run on CPU only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint in output-dir",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=500,
        help="Save checkpoint every N steps (default: 500)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log training metrics every N steps (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    return parser.parse_args()


def load_dataset(path: str, max_seq_len: int) -> list[dict]:
    """Load JSONL training dataset.

    Expected format per line:
        {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    or:
        {"text": "raw training text"}
    """
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main() -> None:
    args = parse_args()

    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        use_rich = True
    except ImportError:
        console = None
        use_rich = False

    # Print configuration
    if use_rich:
        console.print("\n[bold]ANE Training Configuration[/bold]\n")
        table = Table()
        table.add_column("Parameter", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Model", args.model_dir)
        table.add_row("Dataset", args.dataset)
        table.add_row("Output", args.output_dir)
        table.add_row("LoRA rank", str(args.lora_rank))
        table.add_row("LoRA alpha", str(args.lora_alpha))
        table.add_row("LoRA targets", ", ".join(args.lora_targets))
        table.add_row("Learning rate", str(args.learning_rate))
        table.add_row("Epochs", str(args.epochs))
        table.add_row("Batch size", str(args.batch_size))
        table.add_row("Grad accum", str(args.gradient_accumulation))
        table.add_row("Max seq len", str(args.max_seq_len))
        table.add_row("Use ANE", str(not args.no_ane))
        console.print(table)
        console.print()
    else:
        print("\nANE Training Configuration")
        print(f"  Model:       {args.model_dir}")
        print(f"  Dataset:     {args.dataset}")
        print(f"  Output:      {args.output_dir}")
        print(f"  LoRA rank:   {args.lora_rank}")
        print(f"  LR:          {args.learning_rate}")
        print(f"  Epochs:      {args.epochs}")
        print()

    # Validate inputs
    if not Path(args.model_dir).exists():
        print(f"Error: model directory not found: {args.model_dir}")
        sys.exit(1)
    if not Path(args.dataset).exists():
        print(f"Error: dataset not found: {args.dataset}")
        sys.exit(1)

    # Load dataset
    msg = "Loading dataset..."
    if use_rich:
        console.print(f"[bold]{msg}[/bold]")
    else:
        print(msg)

    dataset = load_dataset(args.dataset, args.max_seq_len)
    msg = f"Loaded {len(dataset)} training examples"
    if use_rich:
        console.print(f"  [green]{msg}[/green]")
    else:
        print(f"  {msg}")

    # Import training modules
    from ane_train.training import (
        TrainerConfig,
        Trainer,
    )

    # Compute total steps for logging
    total_steps = (len(dataset) * args.epochs) // (
        args.batch_size * args.gradient_accumulation
    )

    # Configure trainer with flat TrainerConfig fields
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer_config = TrainerConfig(
        train_data_path=args.dataset,
        seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_targets,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        total_steps=total_steps,
        checkpoint_dir=str(output_dir),
        save_interval_steps=args.checkpoint_interval,
        log_interval_steps=args.log_interval,
        use_ane=not args.no_ane,
        seed=args.seed,
    )

    # Initialize trainer
    msg = "Initializing trainer..."
    if use_rich:
        console.print(f"\n[bold]{msg}[/bold]")
    else:
        print(f"\n{msg}")

    trainer = Trainer(trainer_config)
    trainer.setup()

    if args.resume:
        trainer.resume()

    # Train
    msg = f"Starting training for {args.epochs} epochs ({total_steps} steps)..."
    if use_rich:
        console.print(f"[bold]{msg}[/bold]\n")
    else:
        print(f"{msg}\n")

    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start

    msg = f"Training complete in {elapsed / 60:.1f} minutes"
    if use_rich:
        console.print(f"\n[bold green]{msg}[/bold green]")
        console.print(f"Checkpoints saved to: {output_dir.resolve()}")
    else:
        print(f"\n{msg}")
        print(f"Checkpoints saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
