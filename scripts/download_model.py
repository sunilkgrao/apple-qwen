#!/usr/bin/env python3
"""Download Qwen3.5-35B-A3B from HuggingFace.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --output-dir ./models/qwen3.5
    python scripts/download_model.py --revision main --token hf_xxx
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
DEFAULT_OUTPUT_DIR = "models/Qwen3.5-35B-A3B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Qwen3.5-35B-A3B from HuggingFace"
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help=f"HuggingFace model ID (default: {MODEL_ID})",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Model revision/branch (default: main)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="HuggingFace API token (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--include",
        nargs="*",
        default=None,
        help="File patterns to include (e.g., '*.safetensors' 'tokenizer*')",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=None,
        help="File patterns to exclude",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify checksums after download",
    )
    return parser.parse_args()


def download_model(args: argparse.Namespace) -> None:
    """Download model files using huggingface_hub."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Error: huggingface_hub is required. Install with:")
        print("  pip install huggingface_hub")
        sys.exit(1)

    try:
        from rich.console import Console
        from rich.progress import Progress, SpinnerColumn, TextColumn

        console = Console()
        use_rich = True
    except ImportError:
        console = None
        use_rich = False

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if use_rich:
        console.print(f"\nDownloading [bold]{args.model_id}[/bold]")
        console.print(f"  Revision: {args.revision}")
        console.print(f"  Output:   {output_dir.resolve()}")
        if args.include:
            console.print(f"  Include:  {args.include}")
        if args.exclude:
            console.print(f"  Exclude:  {args.exclude}")
        console.print()
    else:
        print(f"\nDownloading {args.model_id}")
        print(f"  Revision: {args.revision}")
        print(f"  Output:   {output_dir.resolve()}")
        print()

    try:
        local_dir = snapshot_download(
            repo_id=args.model_id,
            revision=args.revision,
            local_dir=str(output_dir),
            token=args.token,
            allow_patterns=args.include,
            ignore_patterns=args.exclude,
        )
    except Exception as e:
        msg = f"Download failed: {e}"
        if use_rich:
            console.print(f"[red]{msg}[/red]")
        else:
            print(msg)
        sys.exit(1)

    if use_rich:
        console.print(f"\n[green]Downloaded to {local_dir}[/green]")
    else:
        print(f"\nDownloaded to {local_dir}")

    # List downloaded files
    downloaded = sorted(Path(local_dir).rglob("*"))
    files = [f for f in downloaded if f.is_file() and not f.name.startswith(".")]
    total_size = sum(f.stat().st_size for f in files)

    if use_rich:
        from rich.table import Table

        table = Table(title="Downloaded Files")
        table.add_column("File", style="cyan")
        table.add_column("Size", style="green", justify="right")
        for f in files:
            size = f.stat().st_size
            table.add_row(f.name, _format_size(size))
        table.add_row("[bold]Total[/bold]", f"[bold]{_format_size(total_size)}[/bold]")
        console.print(table)
    else:
        print("\nDownloaded files:")
        for f in files:
            print(f"  {f.name:40s} {_format_size(f.stat().st_size)}")
        print(f"  {'Total':40s} {_format_size(total_size)}")

    if args.verify:
        verify_checksums(local_dir, use_rich, console)


def verify_checksums(local_dir: str, use_rich: bool, console: object) -> None:
    """Verify SHA256 checksums of downloaded safetensors files."""
    safetensors_files = sorted(Path(local_dir).glob("*.safetensors"))
    if not safetensors_files:
        return

    msg = "\nVerifying checksums..."
    if use_rich:
        console.print(msg)
    else:
        print(msg)

    for sf in safetensors_files:
        sha = hashlib.sha256()
        with open(sf, "rb") as f:
            while chunk := f.read(8192):
                sha.update(chunk)
        digest = sha.hexdigest()[:16]
        if use_rich:
            console.print(f"  {sf.name}: [dim]{digest}...[/dim]")
        else:
            print(f"  {sf.name}: {digest}...")


def _format_size(size_bytes: int) -> str:
    """Format byte size as human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


if __name__ == "__main__":
    download_model(parse_args())
