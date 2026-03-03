"""Tests for ane_train.training.lora.

Tests LoRAConfig, LoRALinear forward/backward, LoRAAdapter,
inject_lora, merge_lora, and unmerge_lora.
"""

import numpy as np
import pytest

from ane_train.training.lora import (
    LoRAAdapter,
    LoRAConfig,
    LoRALinear,
    inject_lora,
    merge_lora,
    unmerge_lora,
)


class TestLoRAConfig:
    """Test LoRA configuration."""

    def test_defaults(self):
        config = LoRAConfig()
        assert config.rank == 16
        assert config.alpha == 32.0
        assert config.dropout == 0.0
        assert "q_proj" in config.target_modules

    def test_scaling(self):
        config = LoRAConfig(rank=16, alpha=32.0)
        assert config.scaling == 2.0

    def test_scaling_different_values(self):
        config = LoRAConfig(rank=8, alpha=16.0)
        assert config.scaling == 2.0

    def test_all_target_modules_without_ffn(self):
        config = LoRAConfig(apply_to_ffn=False)
        modules = config.all_target_modules()
        assert "q_proj" in modules
        assert "gate_proj" not in modules

    def test_all_target_modules_with_ffn(self):
        config = LoRAConfig(apply_to_ffn=True)
        modules = config.all_target_modules()
        assert "q_proj" in modules
        assert "gate_proj" in modules
        assert "up_proj" in modules
        assert "down_proj" in modules


class TestLoRALinear:
    """Test single LoRA adapter."""

    def test_init_shapes(self):
        lora = LoRALinear(in_dim=64, out_dim=128, rank=8, scaling=2.0)
        assert lora.A.shape == (8, 64)
        assert lora.B.shape == (128, 8)

    def test_b_initialized_to_zero(self):
        lora = LoRALinear(in_dim=32, out_dim=64, rank=4, scaling=1.0)
        np.testing.assert_array_equal(lora.B, 0)

    def test_initial_delta_is_zero(self):
        """Initial LoRA output should be zero (B=0)."""
        lora = LoRALinear(in_dim=32, out_dim=64, rank=4, scaling=1.0)
        x = np.random.randn(4, 32).astype(np.float32)
        delta = lora.forward(x, training=False)
        np.testing.assert_array_equal(delta, 0)

    def test_forward_output_shape(self):
        lora = LoRALinear(in_dim=32, out_dim=64, rank=4, scaling=1.0)
        x = np.random.randn(4, 32).astype(np.float32)
        delta = lora.forward(x)
        assert delta.shape == (4, 64)

    def test_forward_3d_input(self):
        lora = LoRALinear(in_dim=32, out_dim=64, rank=4, scaling=1.0)
        x = np.random.randn(2, 4, 32).astype(np.float32)
        delta = lora.forward(x)
        assert delta.shape == (2, 4, 64)

    def test_backward_output_shape(self):
        lora = LoRALinear(in_dim=32, out_dim=64, rank=4, scaling=1.0)
        x = np.random.randn(4, 32).astype(np.float32)
        lora.forward(x, training=True)
        grad_out = np.random.randn(4, 64).astype(np.float32)
        dx = lora.backward(grad_out)
        assert dx.shape == (4, 32)

    def test_backward_accumulates_gradients(self):
        lora = LoRALinear(in_dim=16, out_dim=32, rank=4, scaling=1.0)
        lora.B = np.random.randn(32, 4).astype(np.float32) * 0.1

        x = np.random.randn(4, 16).astype(np.float32)
        lora.forward(x, training=True)
        grad_out = np.ones((4, 32), dtype=np.float32)
        lora.backward(grad_out)

        # Gradients should be non-zero
        assert np.any(lora.grad_A != 0)
        assert np.any(lora.grad_B != 0)

    def test_zero_grad(self):
        lora = LoRALinear(in_dim=16, out_dim=32, rank=4, scaling=1.0)
        lora.grad_A.fill(1.0)
        lora.grad_B.fill(1.0)
        lora.zero_grad()
        np.testing.assert_array_equal(lora.grad_A, 0)
        np.testing.assert_array_equal(lora.grad_B, 0)

    def test_get_delta_weight(self):
        lora = LoRALinear(in_dim=16, out_dim=32, rank=4, scaling=2.0)
        delta = lora.get_delta_weight()
        assert delta.shape == (32, 16)
        # With B=0, delta should be zero
        np.testing.assert_array_equal(delta, 0)

    def test_num_params(self):
        lora = LoRALinear(in_dim=64, out_dim=128, rank=8, scaling=1.0)
        assert lora.num_params == 8 * (64 + 128)

    def test_memory_bytes(self):
        lora = LoRALinear(in_dim=64, out_dim=128, rank=8, scaling=1.0)
        expected = lora.num_params * 2 * 4  # params + grads, float32
        assert lora.memory_bytes == expected

    def test_state_dict_roundtrip(self):
        lora = LoRALinear(in_dim=16, out_dim=32, rank=4, scaling=1.0)
        lora.A = np.random.randn(4, 16).astype(np.float32)
        lora.B = np.random.randn(32, 4).astype(np.float32)

        state = lora.state_dict()
        lora2 = LoRALinear(in_dim=16, out_dim=32, rank=4, scaling=1.0)
        lora2.load_state_dict(state)

        np.testing.assert_array_equal(lora2.A, lora.A)
        np.testing.assert_array_equal(lora2.B, lora.B)

    def test_backward_3d_input(self):
        lora = LoRALinear(in_dim=16, out_dim=32, rank=4, scaling=1.0)
        lora.B = np.random.randn(32, 4).astype(np.float32) * 0.1
        x = np.random.randn(2, 4, 16).astype(np.float32)
        lora.forward(x, training=True)
        grad_out = np.random.randn(2, 4, 32).astype(np.float32)
        dx = lora.backward(grad_out)
        assert dx.shape == (2, 4, 16)


class TestLoRAAdapter:
    """Test the LoRA adapter collection."""

    def test_add_and_get_module(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        lora = adapter.add_module("layer_0.q_proj", in_dim=32, out_dim=64)
        assert adapter.get_module("layer_0.q_proj") is lora
        assert adapter.get_module("nonexistent") is None

    def test_total_params(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        adapter.add_module("a", 16, 32)
        adapter.add_module("b", 32, 64)
        expected = 4 * (16 + 32) + 4 * (32 + 64)
        assert adapter.total_params == expected

    def test_param_groups(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        adapter.add_module("layer_0.q_proj", 16, 32)
        groups = adapter.param_groups()
        assert len(groups) == 2  # A and B for each module
        names = [g[0] for g in groups]
        assert "layer_0.q_proj.A" in names
        assert "layer_0.q_proj.B" in names

    def test_zero_grad(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        lora = adapter.add_module("a", 16, 32)
        lora.grad_A.fill(1.0)
        lora.grad_B.fill(1.0)
        adapter.zero_grad()
        np.testing.assert_array_equal(lora.grad_A, 0)
        np.testing.assert_array_equal(lora.grad_B, 0)

    def test_state_dict_roundtrip(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        adapter.add_module("a", 16, 32)
        adapter.modules["a"].A = np.random.randn(4, 16).astype(np.float32)

        state = adapter.state_dict()
        adapter2 = LoRAAdapter(config)
        adapter2.add_module("a", 16, 32)
        adapter2.load_state_dict(state)

        np.testing.assert_array_equal(
            adapter2.modules["a"].A, adapter.modules["a"].A,
        )

    def test_load_unknown_module_raises(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        with pytest.raises(KeyError, match="Unknown LoRA module"):
            adapter.load_state_dict({"nonexistent": {"A": np.zeros((4, 16)), "B": np.zeros((32, 4))}})


class TestInjectLora:
    """Test inject_lora factory function."""

    def test_basic_injection(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = inject_lora(config, num_layers=2, dim=32, hidden_dim=64)
        # 4 target modules per layer (q, k, v, o), 2 layers
        assert len(adapter.modules) == 8

    def test_with_ffn(self):
        config = LoRAConfig(rank=4, alpha=8.0, apply_to_ffn=True)
        adapter = inject_lora(config, num_layers=2, dim=32, hidden_dim=64)
        # 4 attn + 3 ffn = 7 per layer, 2 layers
        assert len(adapter.modules) == 14

    def test_module_names(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = inject_lora(config, num_layers=1, dim=32, hidden_dim=64)
        names = list(adapter.modules.keys())
        assert "layer_0.q_proj" in names
        assert "layer_0.k_proj" in names
        assert "layer_0.v_proj" in names
        assert "layer_0.o_proj" in names


class TestMergeUnmerge:
    """Test LoRA weight merge and unmerge."""

    def test_merge_and_unmerge_roundtrip(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)
        lora = adapter.add_module("proj", 16, 32)
        # Set non-zero B so delta is non-zero
        lora.B = np.random.randn(32, 4).astype(np.float32) * 0.1

        base = {"proj": np.random.randn(32, 16).astype(np.float32)}
        merged = merge_lora(base, adapter)

        # Merged should differ from base
        assert not np.allclose(merged["proj"], base["proj"])

        # Unmerge should recover base
        recovered = unmerge_lora(merged, adapter)
        np.testing.assert_allclose(recovered["proj"], base["proj"], atol=1e-6)

    def test_merge_passthrough_non_lora(self):
        config = LoRAConfig(rank=4, alpha=8.0)
        adapter = LoRAAdapter(config)

        base = {"other_weight": np.ones((4, 4), dtype=np.float32)}
        merged = merge_lora(base, adapter)
        np.testing.assert_array_equal(merged["other_weight"], base["other_weight"])
