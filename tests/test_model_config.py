"""Tests for ane_train.model.config.

Tests Qwen35Config properties, defaults, computed properties,
and layer type patterns.
"""

import pytest

from ane_train.model.config import Qwen35Config


class TestQwen35ConfigDefaults:
    """Test default configuration values."""

    def test_default_hidden_size(self):
        config = Qwen35Config()
        assert config.hidden_size == 2048

    def test_default_num_layers(self):
        config = Qwen35Config()
        assert config.num_hidden_layers == 40

    def test_default_vocab_size(self):
        config = Qwen35Config()
        assert config.vocab_size == 248320

    def test_default_num_experts(self):
        config = Qwen35Config()
        assert config.num_experts == 256

    def test_default_num_experts_per_tok(self):
        config = Qwen35Config()
        assert config.num_experts_per_tok == 8

    def test_default_layer_types_length(self):
        config = Qwen35Config()
        assert len(config.layer_types) == 40


class TestQwen35ConfigLayerPattern:
    """Test the layer type pattern: 3 linear + 1 full, repeated 10x."""

    def test_layer_types_pattern(self):
        """Each block of 4 should be 3 linear_attention + 1 full_attention."""
        config = Qwen35Config()
        for block in range(10):
            base = block * 4
            assert config.layer_types[base] == "linear_attention"
            assert config.layer_types[base + 1] == "linear_attention"
            assert config.layer_types[base + 2] == "linear_attention"
            assert config.layer_types[base + 3] == "full_attention"

    def test_num_linear_attention_layers(self):
        config = Qwen35Config()
        assert config.num_linear_attention_layers == 30

    def test_num_full_attention_layers(self):
        config = Qwen35Config()
        assert config.num_full_attention_layers == 10

    def test_custom_layer_types(self):
        """Custom layer_types should override the default pattern."""
        config = Qwen35Config(
            num_hidden_layers=2,
            layer_types=["full_attention", "linear_attention"],
        )
        assert config.num_linear_attention_layers == 1
        assert config.num_full_attention_layers == 1


class TestQwen35ConfigComputedProperties:
    """Test computed dimension properties."""

    def test_linear_key_dim(self):
        config = Qwen35Config()
        expected = config.linear_num_key_heads * config.linear_key_head_dim
        assert config.linear_key_dim == expected
        assert config.linear_key_dim == 16 * 128  # 2048

    def test_linear_value_dim(self):
        config = Qwen35Config()
        expected = config.linear_num_value_heads * config.linear_value_head_dim
        assert config.linear_value_dim == expected
        assert config.linear_value_dim == 32 * 128  # 4096

    def test_full_attn_dim(self):
        config = Qwen35Config()
        expected = config.num_attention_heads * config.head_dim
        assert config.full_attn_dim == expected
        assert config.full_attn_dim == 16 * 256  # 4096

    def test_rotary_dim(self):
        config = Qwen35Config()
        expected = int(config.head_dim * config.partial_rotary_factor)
        assert config.rotary_dim == expected
        assert config.rotary_dim == 64  # 256 * 0.25

    def test_conv_dim(self):
        """conv_dim = key_dim*2 + value_dim*2."""
        config = Qwen35Config()
        expected = config.linear_key_dim * 2 + config.linear_value_dim * 2
        assert config.conv_dim == expected

    def test_small_config_properties(self, small_config):
        """Test computed properties with small test config."""
        assert small_config.linear_key_dim == 4 * 16  # 64
        assert small_config.linear_value_dim == 8 * 16  # 128
        assert small_config.num_linear_attention_layers == 3
        assert small_config.num_full_attention_layers == 1
        assert small_config.rotary_dim == int(16 * 0.25)  # 4
