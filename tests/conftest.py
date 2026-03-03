"""Shared pytest fixtures for ane-train test suite.

Provides mock ANE clients, small test model configs, sample tensors,
and temporary directories. All tests run on CPU without real ANE hardware.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np
import pytest

from ane_train.model.config import Qwen35Config


# ---------------------------------------------------------------------------
# Custom pytest markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "ane: tests requiring real ANE hardware")


# ---------------------------------------------------------------------------
# Small test config (reduced dimensions for fast tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def small_config() -> Qwen35Config:
    """A tiny Qwen3.5 config for fast unit tests.

    hidden_size=64, 4 layers, 4 experts, etc.
    """
    return Qwen35Config(
        hidden_size=64,
        num_hidden_layers=4,
        vocab_size=256,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        layer_types=[
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
        ],
    )


@pytest.fixture
def tiny_config() -> Qwen35Config:
    """Even tinier config for single-layer tests."""
    return Qwen35Config(
        hidden_size=32,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        layer_types=["linear_attention"],
    )


# ---------------------------------------------------------------------------
# Random number generator (reproducible)
# ---------------------------------------------------------------------------

@pytest.fixture
def rng() -> np.random.Generator:
    """Reproducible random number generator."""
    return np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Sample tensors
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_hidden(small_config, rng) -> np.ndarray:
    """Sample hidden states [batch=1, seq=8, hidden_size]."""
    return rng.standard_normal(
        (1, 8, small_config.hidden_size)
    ).astype(np.float32)


@pytest.fixture
def sample_tokens(small_config, rng) -> np.ndarray:
    """Sample token ids [batch=1, seq=8]."""
    return rng.integers(0, small_config.vocab_size, size=(1, 8)).astype(np.int32)


# ---------------------------------------------------------------------------
# Temporary directories
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir(tmp_path):
    """Pytest-managed temporary directory."""
    return tmp_path


@pytest.fixture
def checkpoint_dir(tmp_path):
    """Temporary directory for checkpoints."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    return ckpt_dir
