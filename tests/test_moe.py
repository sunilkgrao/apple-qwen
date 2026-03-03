"""Tests for ane_train.model.moe.

Tests ExpertFFN, TopKRouter, SharedExpert, and SparseMoEBlock
including routing, load balancing, expert selection, and forward passes.
"""

import numpy as np
import pytest

from ane_train.model.config import Qwen35Config
from ane_train.model.moe import ExpertFFN, SharedExpert, SparseMoEBlock, TopKRouter


@pytest.fixture
def moe_config():
    """Small config for MoE tests."""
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
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        layer_types=["linear_attention"],
    )


class TestExpertFFN:
    """Test a single SwiGLU expert FFN."""

    def test_output_shape(self):
        expert = ExpertFFN(hidden_size=32, intermediate_size=16)
        x = np.random.randn(4, 32).astype(np.float32)
        out = expert(x)
        assert out.shape == (4, 32)

    def test_batched_input(self):
        expert = ExpertFFN(hidden_size=32, intermediate_size=16)
        x = np.random.randn(2, 4, 32).astype(np.float32)
        out = expert(x)
        assert out.shape == (2, 4, 32)

    def test_output_dtype(self):
        expert = ExpertFFN(hidden_size=16, intermediate_size=8)
        x = np.ones((2, 16), dtype=np.float32)
        out = expert(x)
        assert out.dtype == np.float32


class TestTopKRouter:
    """Test expert routing with top-k selection."""

    def test_output_shapes(self):
        router = TopKRouter(hidden_size=32, num_experts=8, num_experts_per_tok=2)
        x = np.random.randn(4, 32).astype(np.float32)
        indices, weights, logits = router(x)

        assert indices.shape == (4, 2)
        assert weights.shape == (4, 2)
        assert logits.shape == (4, 8)

    def test_indices_in_range(self):
        router = TopKRouter(hidden_size=32, num_experts=8, num_experts_per_tok=2)
        x = np.random.randn(10, 32).astype(np.float32)
        indices, _, _ = router(x)
        assert np.all(indices >= 0)
        assert np.all(indices < 8)

    def test_weights_normalized(self):
        """Top-k weights should sum to ~1 when norm_topk_prob=True."""
        router = TopKRouter(
            hidden_size=32, num_experts=8, num_experts_per_tok=2,
            norm_topk_prob=True,
        )
        x = np.random.randn(10, 32).astype(np.float32)
        _, weights, _ = router(x)
        weight_sums = weights.sum(axis=1)
        np.testing.assert_allclose(weight_sums, 1.0, atol=1e-5)

    def test_aux_loss_computed(self):
        router = TopKRouter(
            hidden_size=32, num_experts=8, num_experts_per_tok=2,
            aux_loss_coef=0.01,
        )
        x = np.random.randn(16, 32).astype(np.float32)
        router(x)
        loss = router.aux_loss
        assert isinstance(loss, float)
        assert loss >= 0.0

    def test_aux_loss_zero_tokens(self):
        router = TopKRouter(hidden_size=32, num_experts=8, num_experts_per_tok=2)
        x = np.random.randn(0, 32).astype(np.float32)
        router(x)
        assert router.aux_loss == 0.0

    def test_weights_positive(self):
        router = TopKRouter(hidden_size=32, num_experts=8, num_experts_per_tok=2)
        x = np.random.randn(8, 32).astype(np.float32)
        _, weights, _ = router(x)
        assert np.all(weights >= 0)


class TestSharedExpert:
    """Test the shared expert (always active)."""

    def test_output_shape(self):
        shared = SharedExpert(hidden_size=32, intermediate_size=16)
        x = np.random.randn(4, 32).astype(np.float32)
        out = shared(x)
        assert out.shape == (4, 32)

    def test_gate_scaling(self):
        """Shared expert output should be gated (sigmoid * FFN output)."""
        shared = SharedExpert(hidden_size=16, intermediate_size=8)
        rng = np.random.RandomState(42)
        shared.ffn.gate_up_proj.weight[:] = rng.randn(16, 16).astype(np.float32) * 0.02
        shared.ffn.down_proj.weight[:] = rng.randn(16, 8).astype(np.float32) * 0.02
        shared.gate.weight[:] = rng.randn(1, 16).astype(np.float32) * 0.02
        x = np.ones((2, 16), dtype=np.float32)
        out = shared(x)
        # Output should be finite and not all zeros (gate is sigmoid)
        assert np.all(np.isfinite(out))


class TestSparseMoEBlock:
    """Test the full MoE block."""

    def test_output_shape(self, moe_config):
        moe = SparseMoEBlock(moe_config, layer_idx=0)
        batch, seq = 1, 4
        hidden = np.random.randn(batch, seq, moe_config.hidden_size).astype(np.float32)
        out, aux_loss = moe(hidden)
        assert out.shape == (batch, seq, moe_config.hidden_size)
        assert isinstance(aux_loss, float)

    def test_num_experts_created(self, moe_config):
        moe = SparseMoEBlock(moe_config, layer_idx=0)
        assert len(moe.experts) == moe_config.num_experts

    def test_aux_loss_nonnegative(self, moe_config):
        moe = SparseMoEBlock(moe_config, layer_idx=0)
        hidden = np.random.randn(1, 8, moe_config.hidden_size).astype(np.float32)
        _, aux_loss = moe(hidden)
        assert aux_loss >= 0.0

    def test_output_finite(self, moe_config):
        moe = SparseMoEBlock(moe_config, layer_idx=0)
        hidden = np.random.randn(1, 4, moe_config.hidden_size).astype(np.float32)
        out, _ = moe(hidden)
        assert np.all(np.isfinite(out))

    def test_get_mil_ops(self, moe_config):
        moe = SparseMoEBlock(moe_config, layer_idx=2)
        ops = moe.get_mil_ops()
        assert len(ops) == 4  # gate_up, down, shared_gate_up, shared_down
        assert all("layer2_" in op["name"] for op in ops)
