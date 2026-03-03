#!/usr/bin/env python3
"""Interactive inference CLI for Qwen3.5-35B-A3B on ANE.

Usage:
    # Interactive chat mode
    python scripts/run_inference.py --model-dir models/Qwen3.5-35B-A3B

    # Single prompt
    python scripts/run_inference.py --model-dir models/Qwen3.5-35B-A3B \
        --prompt "Explain quantum computing"

    # With quantization
    python scripts/run_inference.py --model-dir models/Qwen3.5-35B-A3B \
        --quantization q4

    # Disable thinking mode
    python scripts/run_inference.py --model-dir models/Qwen3.5-35B-A3B \
        --no-thinking
"""

from __future__ import annotations

import argparse
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference with Qwen3.5-35B-A3B on Apple Neural Engine"
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to model directory with safetensors + tokenizer files",
    )
    parser.add_argument(
        "--lora-dir",
        default=None,
        help="Path to LoRA adapter weights (optional)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Single prompt (non-interactive mode)",
    )
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant.",
        help="System prompt for chat mode",
    )
    parser.add_argument(
        "--quantization",
        choices=["q4", "q8"],
        default=None,
        help="Weight quantization level",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum new tokens to generate (default: 2048)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Top-k sampling (default: 20)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="Top-p nucleus sampling (default: 0.8)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty (default: 1.0, no penalty)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning mode",
    )
    parser.add_argument(
        "--no-ane",
        action="store_true",
        help="Run on CPU only (no ANE)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print performance profile after generation",
    )
    return parser.parse_args()


def load_engine(args: argparse.Namespace):
    """Load the inference engine and tokenizer."""
    from ane_train.inference.engine import InferenceConfig, InferenceEngine
    from ane_train.inference.tokenizer import Qwen35Tokenizer

    try:
        from rich.console import Console

        console = Console()
        use_rich = True
    except ImportError:
        console = None
        use_rich = False

    msg = f"Loading model from {args.model_dir}..."
    if use_rich:
        console.print(f"\n[bold]{msg}[/bold]")
    else:
        print(f"\n{msg}")

    start = time.perf_counter()

    config = InferenceConfig(
        model_path=args.model_dir,
        quantization=args.quantization,
        use_ane=not args.no_ane,
        lora_path=args.lora_dir,
    )
    engine = InferenceEngine(config)
    engine.load()

    tokenizer = Qwen35Tokenizer(args.model_dir)

    elapsed = time.perf_counter() - start
    msg = f"Model loaded in {elapsed:.1f}s"
    if use_rich:
        console.print(f"[green]{msg}[/green]\n")
    else:
        print(f"{msg}\n")

    return engine, tokenizer, use_rich, console


def single_prompt_mode(args: argparse.Namespace) -> None:
    """Generate response for a single prompt."""
    from ane_train.inference.generation import GenerationConfig, generate
    from ane_train.inference.tokenizer import ChatMessage

    engine, tokenizer, use_rich, console = load_engine(args)

    messages = [
        ChatMessage(role="system", content=args.system_prompt),
        ChatMessage(role="user", content=args.prompt),
    ]
    enable_thinking = not args.no_thinking
    formatted = tokenizer.format_chat(messages, enable_thinking=enable_thinking)

    gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_token_ids=tokenizer.get_stop_token_ids(),
        do_sample=args.temperature > 0,
        seed=args.seed,
    )

    # Stream output
    start = time.perf_counter()
    token_count = 0
    for text in generate(engine, tokenizer, formatted, gen_config):
        print(text, end="", flush=True)
        token_count += 1
    elapsed = time.perf_counter() - start

    print()
    if use_rich:
        console.print(
            f"\n[dim]{token_count} tokens in {elapsed:.1f}s "
            f"({token_count / elapsed:.1f} tok/s)[/dim]"
        )
    else:
        print(f"\n{token_count} tokens in {elapsed:.1f}s ({token_count / elapsed:.1f} tok/s)")


def interactive_mode(args: argparse.Namespace) -> None:
    """Interactive chat mode with streaming output."""
    from ane_train.inference.generation import GenerationConfig, generate
    from ane_train.inference.tokenizer import ChatMessage

    engine, tokenizer, use_rich, console = load_engine(args)

    if use_rich:
        console.print("[bold]Interactive Chat Mode[/bold]")
        console.print("Type your message and press Enter. Type 'quit' to exit.")
        console.print("Commands: /clear (reset), /thinking (toggle), /temp <float>\n")
    else:
        print("Interactive Chat Mode")
        print("Type your message and press Enter. Type 'quit' to exit.")
        print("Commands: /clear (reset), /thinking (toggle), /temp <float>\n")

    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=args.system_prompt),
    ]
    enable_thinking = not args.no_thinking
    temperature = args.temperature

    while True:
        try:
            if use_rich:
                user_input = console.input("[bold cyan]You:[/bold cyan] ")
            else:
                user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        if user_input.lower() == "quit":
            break

        # Handle commands
        if user_input.startswith("/"):
            if user_input == "/clear":
                messages = [ChatMessage(role="system", content=args.system_prompt)]
                engine.reset()
                print("Conversation cleared.\n")
                continue
            elif user_input == "/thinking":
                enable_thinking = not enable_thinking
                state = "on" if enable_thinking else "off"
                print(f"Thinking mode: {state}\n")
                continue
            elif user_input.startswith("/temp "):
                try:
                    temperature = float(user_input.split()[1])
                    print(f"Temperature set to {temperature}\n")
                except (ValueError, IndexError):
                    print("Usage: /temp <float>\n")
                continue

        messages.append(ChatMessage(role="user", content=user_input))
        formatted = tokenizer.format_chat(messages, enable_thinking=enable_thinking)

        gen_config = GenerationConfig(
            max_new_tokens=args.max_tokens,
            temperature=temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            stop_token_ids=tokenizer.get_stop_token_ids(),
            do_sample=temperature > 0,
            seed=args.seed,
        )

        # Generate with streaming
        if use_rich:
            console.print("[bold green]Assistant:[/bold green] ", end="")
        else:
            print("Assistant: ", end="")

        response_parts: list[str] = []
        start = time.perf_counter()
        token_count = 0

        engine.reset()  # Reset for full re-encoding (simplification)

        for text in generate(engine, tokenizer, formatted, gen_config):
            print(text, end="", flush=True)
            response_parts.append(text)
            token_count += 1

        elapsed = time.perf_counter() - start
        print()

        # Post-process thinking
        full_response = "".join(response_parts)
        thinking, answer = tokenizer.extract_thinking(full_response)
        if thinking:
            messages.append(ChatMessage(role="assistant", content=answer))
        else:
            messages.append(ChatMessage(role="assistant", content=full_response))

        if use_rich:
            console.print(
                f"[dim]({token_count} tokens, {elapsed:.1f}s, "
                f"{token_count / max(elapsed, 0.001):.1f} tok/s)[/dim]\n"
            )
        else:
            print(f"({token_count} tokens, {elapsed:.1f}s, "
                  f"{token_count / max(elapsed, 0.001):.1f} tok/s)\n")


def main() -> None:
    args = parse_args()

    if args.prompt:
        single_prompt_mode(args)
    else:
        interactive_mode(args)


if __name__ == "__main__":
    main()
