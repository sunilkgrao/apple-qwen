"""Qwen3.5-35B-A3B model architecture for Apple Neural Engine execution."""

from ane_train.model.config import Qwen35Config
from ane_train.model.qwen_model import Qwen35ForCausalLM

__all__ = ["Qwen35Config", "Qwen35ForCausalLM"]
