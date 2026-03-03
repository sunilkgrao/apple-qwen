"""Tests for ane_train.model.delta_net.

Tests GatedDeltaNetState construction, GatedDeltaNet forward pass,
shape checks, recurrent state updates, and MIL op generation.
"""

import numpy as np
import pytest

from ane_train.model.config import Qwen35Config
from ane_train.model.delta_net import GatedDeltaNet, GatedDeltaNetState
from ane_train.model.layers import LinearLayer


def _randomize_weights(layer):
    """Fill layer weights with random values for testing."""
    rng = np.random.RandomState(42)
    for attr in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]:
        obj = getattr(layer, attr, None)
        if isinstance(obj, LinearLayer):
            obj.weight[:] = rng.randn(*obj.weight.shape).astype(np.float32) * 0.02
    layer.conv.weight[:] = rng.randn(*layer.conv.weight.shape).astype(np.float32) * 0.1


@pytest.fixture
def delta_config():
    """Small config for DeltaNet tests."""
    return Qwen35Config(
        hidden_size=64,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        layer_types=["linear_attention"],
    )


class TestGatedDeltaNetState:
    """Test recurrent state container."""

    def test_init_shapes(self):
        state = GatedDeltaNetState(
            batch_size=2,
            num_heads=4,
            key_head_dim=16,
            value_head_dim=8,
            conv_channels=32,
            conv_kernel_size=4,
        )
        assert state.recurrent_state.shape == (2, 4, 16, 8)
        assert state.conv_state.shape == (2, 32, 3)  # kernel_size - 1

    def test_init_zeros(self):
        state = GatedDeltaNetState(
            batch_size=1, num_heads=2, key_head_dim=4,
            value_head_dim=4, conv_channels=8, conv_kernel_size=4,
        )
        assert np.all(state.recurrent_state == 0)
        assert np.all(state.conv_state == 0)


class TestGatedDeltaNet:
    """Test GatedDeltaNet layer."""

    def test_init(self, delta_config):
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        assert layer.num_k_heads == 4
        assert layer.num_v_heads == 8
        assert layer.head_k_dim == 16
        assert layer.head_v_dim == 16

    def test_forward_output_shape(self, delta_config):
        """Forward pass should produce [batch, seq, hidden_size]."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        batch, seq = 1, 4
        hidden = np.random.randn(batch, seq, delta_config.hidden_size).astype(np.float32)

        output, new_state = layer(hidden)
        assert output.shape == (batch, seq, delta_config.hidden_size)
        assert new_state is not None

    def test_forward_creates_state_if_none(self, delta_config):
        """Passing state=None should create and return a new state."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        hidden = np.random.randn(1, 2, delta_config.hidden_size).astype(np.float32)

        output, state = layer(hidden, state=None)
        assert state is not None
        assert state.recurrent_state.shape == (
            1, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim,
        )

    def test_forward_with_existing_state(self, delta_config):
        """Forward with an existing state should update it."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        _randomize_weights(layer)
        batch, seq = 1, 2
        hidden = np.random.randn(batch, seq, delta_config.hidden_size).astype(np.float32)

        # First pass
        _, state1 = layer(hidden)

        # Second pass with existing state
        hidden2 = np.random.randn(batch, seq, delta_config.hidden_size).astype(np.float32)
        output2, state2 = layer(hidden2, state=state1)

        assert output2.shape == (batch, seq, delta_config.hidden_size)
        # State should have changed
        assert not np.allclose(state1.recurrent_state, state2.recurrent_state)

    def test_separate_projections(self, delta_config):
        """Separate projections should produce correct shapes."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        key_dim = layer.num_k_heads * layer.head_k_dim
        value_dim = layer.num_v_heads * layer.head_v_dim

        x = np.random.randn(1, 4, delta_config.hidden_size).astype(np.float32)
        qkv = layer.in_proj_qkv(x)
        z = layer.in_proj_z(x)
        a = layer.in_proj_a(x)
        b = layer.in_proj_b(x)

        assert qkv.shape == (1, 4, key_dim * 2 + value_dim)
        assert z.shape == (1, 4, value_dim)
        assert a.shape == (1, 4, layer.num_v_heads)
        assert b.shape == (1, 4, layer.num_v_heads)

    def test_recurrent_step(self, delta_config):
        """_recurrent_step should update state and produce output."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        batch = 1

        q = np.random.randn(batch, layer.num_k_heads, layer.head_k_dim).astype(np.float32)
        k = np.random.randn(batch, layer.num_k_heads, layer.head_k_dim).astype(np.float32)
        v = np.random.randn(batch, layer.num_v_heads, layer.head_v_dim).astype(np.float32)
        alpha_log = np.ones((batch, layer.num_v_heads), dtype=np.float32) * -0.1
        beta = np.ones((batch, layer.num_v_heads), dtype=np.float32) * 0.5
        state = np.zeros(
            (batch, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim),
            dtype=np.float32,
        )

        output, new_state = layer._recurrent_step(q, k, v, alpha_log, beta, state)
        assert output.shape == (batch, layer.num_v_heads, layer.head_v_dim)
        assert new_state.shape == state.shape
        # State should no longer be all zeros
        assert not np.allclose(new_state, 0)

    def test_get_mil_ops(self, delta_config):
        """get_mil_ops should return ops list with correct structure."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        ops = layer.get_mil_ops()

        assert len(ops) == 7
        op_names = [op["name"] for op in ops]
        assert "layer0_deltanet_qkv" in op_names
        assert "layer0_deltanet_z" in op_names
        assert "layer0_deltanet_a" in op_names
        assert "layer0_deltanet_b" in op_names
        assert "layer0_deltanet_conv" in op_names
        assert "layer0_deltanet_recurrent" in op_names
        assert "layer0_deltanet_out" in op_names

    def test_batch_dimension(self, delta_config):
        """Forward should work with batch > 1."""
        layer = GatedDeltaNet(delta_config, layer_idx=0)
        batch, seq = 2, 3
        hidden = np.random.randn(batch, seq, delta_config.hidden_size).astype(np.float32)

        output, state = layer(hidden)
        assert output.shape == (batch, seq, delta_config.hidden_size)
        assert state.recurrent_state.shape[0] == batch
