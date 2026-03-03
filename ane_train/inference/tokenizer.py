"""Tokenizer wrapper for Qwen3.5-35B-A3B.

Wraps the HuggingFace Qwen2Tokenizer with convenience methods
for chat template formatting, special token handling, and streaming decode.

Qwen3.5 uses:
- Tokenizer class: Qwen2Tokenizer
- EOS token: <|im_end|>
- Pad token: <|endoftext|>
- Chat format: ChatML with <|im_start|> / <|im_end|> tags
- Thinking mode: <think>...</think> tags for chain-of-thought
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ChatMessage:
    """A single message in a conversation."""

    role: str  # "system", "user", "assistant", "tool"
    content: str


class Qwen35Tokenizer:
    """Wrapper around HuggingFace tokenizer for Qwen3.5-35B-A3B.

    Handles chat template formatting, special tokens, and
    incremental decoding for streaming output.
    """

    # Special token strings
    IM_START = "<|im_start|>"
    IM_END = "<|im_end|>"
    ENDOFTEXT = "<|endoftext|>"
    THINK_START = "<think>"
    THINK_END = "</think>"

    def __init__(self, model_path: str | Path) -> None:
        """Initialize tokenizer from a model directory.

        Args:
            model_path: Path to directory containing tokenizer files,
                        or HuggingFace model ID.
        """
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=True,
        )

        # Cache special token IDs
        self._eos_id: int | None = self._tokenizer.eos_token_id
        self._pad_id: int | None = self._tokenizer.pad_token_id
        self._im_start_id: int | None = self._tokenizer.convert_tokens_to_ids(
            self.IM_START
        )
        self._im_end_id: int | None = self._tokenizer.convert_tokens_to_ids(
            self.IM_END
        )

        # For streaming decode: track previous token count
        self._decode_offset: int = 0

    @property
    def eos_token_id(self) -> int | None:
        """End-of-sequence token ID (<|im_end|>)."""
        return self._eos_id

    @property
    def pad_token_id(self) -> int | None:
        """Padding token ID (<|endoftext|>)."""
        return self._pad_id

    @property
    def im_start_id(self) -> int | None:
        """<|im_start|> token ID."""
        return self._im_start_id

    @property
    def im_end_id(self) -> int | None:
        """<|im_end|> token ID."""
        return self._im_end_id

    @property
    def vocab_size(self) -> int:
        """Size of the vocabulary."""
        return len(self._tokenizer)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
    ) -> list[int]:
        """Encode text to token IDs.

        Args:
            text: Input text.
            add_special_tokens: Whether to add special tokens.

        Returns:
            List of token IDs.
        """
        return self._tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        )

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode token IDs to text.

        Args:
            token_ids: List of token IDs.
            skip_special_tokens: Whether to skip special tokens in output.

        Returns:
            Decoded text string.
        """
        return self._tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def format_chat(
        self,
        messages: list[ChatMessage],
        enable_thinking: bool = True,
        add_generation_prompt: bool = True,
    ) -> str:
        """Format a conversation using the Qwen3.5 chat template.

        Uses ChatML format:
            <|im_start|>system
            {system_message}<|im_end|>
            <|im_start|>user
            {user_message}<|im_end|>
            <|im_start|>assistant

        When enable_thinking=True (default), the model will produce
        <think>...</think> blocks before its response.

        Args:
            messages: List of chat messages.
            enable_thinking: Whether to enable thinking/reasoning mode.
            add_generation_prompt: Whether to add the assistant prompt at the end.

        Returns:
            Formatted prompt string.
        """
        # Try using the tokenizer's built-in chat template
        try:
            msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
            return self._tokenizer.apply_chat_template(
                msg_dicts,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        except Exception:
            # Fallback to manual formatting
            return self._manual_format_chat(
                messages, enable_thinking, add_generation_prompt
            )

    def _manual_format_chat(
        self,
        messages: list[ChatMessage],
        enable_thinking: bool,
        add_generation_prompt: bool,
    ) -> str:
        """Manual ChatML formatting as fallback."""
        parts: list[str] = []

        for msg in messages:
            parts.append(f"{self.IM_START}{msg.role}\n{msg.content}{self.IM_END}\n")

        if add_generation_prompt:
            if enable_thinking:
                parts.append(f"{self.IM_START}assistant\n{self.THINK_START}\n")
            else:
                parts.append(f"{self.IM_START}assistant\n")

        return "".join(parts)

    def encode_chat(
        self,
        messages: list[ChatMessage],
        enable_thinking: bool = True,
    ) -> list[int]:
        """Format and encode a conversation to token IDs.

        Args:
            messages: List of chat messages.
            enable_thinking: Whether to enable thinking mode.

        Returns:
            List of token IDs.
        """
        formatted = self.format_chat(messages, enable_thinking=enable_thinking)
        return self.encode(formatted, add_special_tokens=False)

    def get_stop_token_ids(self) -> list[int]:
        """Get all token IDs that should stop generation.

        Returns:
            List of stop token IDs (eos, im_end).
        """
        stop_ids: list[int] = []
        if self._eos_id is not None:
            stop_ids.append(self._eos_id)
        if self._im_end_id is not None and self._im_end_id != self._eos_id:
            stop_ids.append(self._im_end_id)
        return stop_ids

    def extract_thinking(self, text: str) -> tuple[str | None, str]:
        """Extract thinking content from a generated response.

        Args:
            text: Generated text that may contain <think>...</think> blocks.

        Returns:
            Tuple of (thinking_content, response_content).
            thinking_content is None if no thinking block found.
        """
        think_start_pos = text.find(self.THINK_START)
        think_end_pos = text.find(self.THINK_END)

        if think_start_pos == -1 or think_end_pos == -1:
            return None, text

        thinking = text[think_start_pos + len(self.THINK_START) : think_end_pos].strip()
        response = text[think_end_pos + len(self.THINK_END) :].strip()
        return thinking, response
