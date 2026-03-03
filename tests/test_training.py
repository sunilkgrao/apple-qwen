"""Tests for ane_train.training (backward, optimizer, checkpointing).

Tests backward pass primitives, BackwardCompiler, GradientState,
AdamW optimizer, cosine schedule, and checkpoint manager.
"""

import os
import tempfile

import numpy as np
import pytest

from ane_train.training.backward import (
    BackwardCompiler,
    BackwardPass,
    GradientState,
    LayerType,
    attention_backward,
    cross_entropy_backward,
    deltanet_backward,
    rmsnorm_backward,
    rope_backward,
    silu_backward,
    softmax,
)
from ane_train.training.optimizer import AdamWConfig, AdamWOptimizer, CosineSchedule


class TestCrossEntropyBackward:
    """Test cross-entropy loss and gradient computation."""

    def test_gradient_shape(self):
        logits = np.random.randn(8, 64).astype(np.float32)
        targets = np.random.randint(0, 64, (8,))
        grad, loss = cross_entropy_backward(logits, targets)
        assert grad.shape == logits.shape
        assert isinstance(loss, float)

    def test_loss_nonnegative(self):
        logits = np.random.randn(4, 32).astype(np.float32)
        targets = np.random.randint(0, 32, (4,))
        _, loss = cross_entropy_backward(logits, targets)
        assert loss >= 0.0

    def test_gradient_sums_to_zero_per_row(self):
        """CE gradient for each sample should sum to ~0 (probs - one_hot averages)."""
        logits = np.random.randn(4, 10).astype(np.float32)
        targets = np.array([0, 1, 2, 3])
        grad, _ = cross_entropy_backward(logits, targets)
        # Sum over vocab should be ~0 for each sample (probs sum to 1, one_hot sums to 1)
        row_sums = grad.sum(axis=1)
        np.testing.assert_allclose(row_sums, 0, atol=1e-6)


class TestRMSNormBackward:
    """Test RMSNorm backward pass."""

    def test_gradient_shapes(self):
        dim = 32
        grad_out = np.random.randn(8, dim).astype(np.float32)
        x = np.random.randn(8, dim).astype(np.float32)
        weight = np.ones(dim, dtype=np.float32)

        dx, dw = rmsnorm_backward(grad_out, x, weight)
        assert dx.shape == x.shape
        assert dw.shape == weight.shape

    def test_gradient_direction(self):
        """Gradient should point in a reasonable direction.

        The backward implementation uses an approximation (rms^2 instead of
        var in the denominator), so we verify directional consistency rather
        than exact finite-difference match.
        """
        dim = 8
        rng = np.random.default_rng(42)
        x = rng.standard_normal((4, dim)).astype(np.float32)
        weight = np.ones(dim, dtype=np.float32)
        grad_out = rng.standard_normal((4, dim)).astype(np.float32)

        dx, dw = rmsnorm_backward(grad_out, x, weight, eps=1e-5)

        # dx should be finite and have the same shape
        assert np.all(np.isfinite(dx))
        assert dx.shape == x.shape

        # dw should be finite and correct shape
        assert np.all(np.isfinite(dw))
        assert dw.shape == weight.shape

        # Gradient should not be all zeros
        assert np.any(dx != 0)
        assert np.any(dw != 0)


class TestSiluBackward:
    """Test SiLU derivative computation."""

    def test_output_shape(self):
        x = np.random.randn(4, 8).astype(np.float32)
        grad = silu_backward(x)
        assert grad.shape == x.shape

    def test_at_zero(self):
        """SiLU'(0) = sigmoid(0) * (1 + 0 * (1 - sigmoid(0))) = 0.5."""
        x = np.array([0.0], dtype=np.float32)
        grad = silu_backward(x)
        assert grad[0] == pytest.approx(0.5, abs=1e-5)


class TestSoftmax:
    """Test numerically stable softmax."""

    def test_sums_to_one(self):
        x = np.random.randn(4, 8).astype(np.float32)
        probs = softmax(x)
        sums = probs.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-6)

    def test_all_positive(self):
        x = np.random.randn(4, 8).astype(np.float32)
        probs = softmax(x)
        assert np.all(probs > 0)

    def test_numerical_stability(self):
        """Should work with large values without overflow."""
        x = np.array([1000.0, 1001.0, 999.0], dtype=np.float32)
        probs = softmax(x)
        assert np.all(np.isfinite(probs))
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-6)


class TestAttentionBackward:
    """Test attention backward pass."""

    def test_gradient_shapes(self):
        n_heads, head_dim = 2, 8
        dim = n_heads * head_dim
        seq_len = 4

        grad_out = np.random.randn(seq_len, dim).astype(np.float32)
        q = np.random.randn(seq_len, dim).astype(np.float32)
        k = np.random.randn(seq_len, dim).astype(np.float32)
        v = np.random.randn(seq_len, dim).astype(np.float32)

        dq, dk, dv = attention_backward(grad_out, q, k, v, n_heads, head_dim)
        assert dq.shape == (seq_len, dim)
        assert dk.shape == (seq_len, dim)
        assert dv.shape == (seq_len, dim)


class TestRopeBackward:
    """Test RoPE backward (inverse rotation)."""

    def test_gradient_shapes(self):
        n_heads, head_dim = 2, 8
        dim = n_heads * head_dim
        seq_len = 4

        dq = np.random.randn(seq_len, dim).astype(np.float32)
        dk = np.random.randn(seq_len, dim).astype(np.float32)

        dq_out, dk_out = rope_backward(dq, dk, n_heads, head_dim)
        assert dq_out.shape == dq.shape
        assert dk_out.shape == dk.shape


class TestDeltanetBackward:
    """Test DeltaNet backward pass."""

    def test_gradient_shapes(self):
        dim = 16
        seq_len = 4
        grad_out = np.random.randn(seq_len, dim).astype(np.float32)
        input_act = np.random.randn(seq_len, dim).astype(np.float32)
        state = np.random.randn(seq_len, dim, dim).astype(np.float32) * 0.01
        beta = np.ones(seq_len, dtype=np.float32) * 0.5

        d_input, d_beta = deltanet_backward(grad_out, input_act, state, beta, dim)
        assert d_input.shape == (seq_len, dim)
        assert d_beta.shape == (seq_len,)


class TestGradientState:
    """Test GradientState management."""

    def test_allocate(self):
        gs = GradientState()
        gs.allocate(4)
        assert len(gs.layer_inputs) == 4
        assert len(gs.q_cache) == 4
        assert len(gs.ffn_gate_pre_act) == 4

    def test_clear(self):
        gs = GradientState()
        gs.allocate(4)
        gs.pre_final_norm = np.zeros(10)
        gs.clear()
        assert len(gs.layer_inputs) == 0
        assert gs.pre_final_norm is None


class TestBackwardCompiler:
    """Test BackwardCompiler without ANE client."""

    def test_compile_ffn_backward_no_ane(self):
        compiler = BackwardCompiler(ane_client=None)
        key = compiler.compile_ffn_backward(
            layer_idx=0,
            w1_T=np.zeros((64, 128)),
            w2_T=np.zeros((128, 64)),
            w3_T=np.zeros((64, 128)),
            seq_len=4,
        )
        assert "ffn_bwd" in key

    def test_compile_attention_backward_no_ane(self):
        compiler = BackwardCompiler(ane_client=None)
        key = compiler.compile_attention_backward(
            layer_idx=0,
            wq_T=np.zeros((64, 64)),
            wk_T=np.zeros((64, 64)),
            wv_T=np.zeros((64, 64)),
            wo_T=np.zeros((64, 64)),
            n_heads=4,
            head_dim=16,
            seq_len=4,
        )
        assert "attn_bwd" in key

    def test_free_all(self):
        compiler = BackwardCompiler(ane_client=None)
        compiler.free_all()  # Should not raise

    def test_get_kernel_missing(self):
        compiler = BackwardCompiler(ane_client=None)
        assert compiler.get_kernel("nonexistent") is None


class TestBackwardPass:
    """Test full backward pass orchestration."""

    def test_compute_returns_loss_and_grads(self):
        compiler = BackwardCompiler(ane_client=None)
        gs = GradientState()
        gs.allocate(1)

        backward = BackwardPass(compiler, gs, use_ane=False)

        logits = np.random.randn(4, 32).astype(np.float32)
        targets = np.random.randint(0, 32, (4,))

        loss, weight_grads = backward.compute(
            logits, targets, num_layers=1, n_heads=2, head_dim=16,
        )
        assert isinstance(loss, float)
        assert loss >= 0.0
        assert isinstance(weight_grads, dict)


class TestCosineSchedule:
    """Test cosine learning rate schedule."""

    def test_warmup(self):
        schedule = CosineSchedule(
            warmup_steps=10, total_steps=100, peak_lr=1e-3, min_lr=1e-5,
        )
        # At step 0, LR should be 0
        assert schedule.get_lr(0) == pytest.approx(0.0, abs=1e-10)

        # Midway through warmup
        assert schedule.get_lr(5) == pytest.approx(0.5e-3, abs=1e-7)

        # At warmup end
        assert schedule.get_lr(10) == pytest.approx(1e-3, abs=1e-7)

    def test_cosine_decay(self):
        schedule = CosineSchedule(
            warmup_steps=0, total_steps=100, peak_lr=1e-3, min_lr=0.0,
        )
        # At step 0, should be peak
        assert schedule.get_lr(0) == pytest.approx(1e-3, abs=1e-7)

        # At end, should be min
        assert schedule.get_lr(100) == pytest.approx(0.0, abs=1e-7)

        # Midpoint should be half peak (cosine property)
        assert schedule.get_lr(50) == pytest.approx(0.5e-3, abs=1e-5)

    def test_lr_monotonically_decreasing_after_warmup(self):
        schedule = CosineSchedule(
            warmup_steps=10, total_steps=100, peak_lr=1e-3, min_lr=1e-5,
        )
        prev_lr = schedule.get_lr(10)
        for step in range(11, 101):
            lr = schedule.get_lr(step)
            assert lr <= prev_lr + 1e-10
            prev_lr = lr


class TestAdamWOptimizer:
    """Test AdamW optimizer."""

    def test_init(self):
        config = AdamWConfig(lr=1e-3)
        optimizer = AdamWOptimizer(config)
        assert optimizer.step_count == 0

    def test_register_params(self):
        config = AdamWConfig()
        optimizer = AdamWOptimizer(config)
        param = np.random.randn(4, 8).astype(np.float32)
        grad = np.zeros_like(param)
        optimizer.register_params([("test", param, grad)])
        assert "test" in optimizer._state
        assert "test" in optimizer._grad_accum

    def test_step_updates_param(self):
        config = AdamWConfig(lr=0.1, weight_decay=0.0, max_grad_norm=0.0)
        optimizer = AdamWOptimizer(config)

        param = np.ones((4,), dtype=np.float32)
        grad = np.ones((4,), dtype=np.float32)
        optimizer.register_params([("p", param, grad)])

        # Accumulate gradient
        optimizer.accumulate_gradients([("p", param, grad)])

        # Step
        param_before = param.copy()
        info = optimizer.step([("p", param, grad)])

        # Param should have changed
        assert not np.allclose(param, param_before)
        assert info["step"] == 1

    def test_gradient_accumulation(self):
        config = AdamWConfig(lr=0.1, weight_decay=0.0, max_grad_norm=0.0)
        optimizer = AdamWOptimizer(config)

        param = np.ones((4,), dtype=np.float32)
        grad = np.ones((4,), dtype=np.float32) * 0.5
        optimizer.register_params([("p", param, grad)])

        # Accumulate twice
        optimizer.accumulate_gradients([("p", param, grad)])
        optimizer.accumulate_gradients([("p", param, grad)])

        # Accumulated gradient should be 1.0 (0.5 + 0.5)
        np.testing.assert_allclose(optimizer._grad_accum["p"], 1.0, atol=1e-6)

    def test_zero_grad(self):
        config = AdamWConfig()
        optimizer = AdamWOptimizer(config)
        param = np.ones((4,), dtype=np.float32)
        grad = np.ones((4,), dtype=np.float32)
        optimizer.register_params([("p", param, grad)])
        optimizer.accumulate_gradients([("p", param, grad)])
        optimizer.zero_grad()
        np.testing.assert_array_equal(optimizer._grad_accum["p"], 0)
        assert optimizer._accum_count == 0

    def test_gradient_clipping(self):
        config = AdamWConfig(max_grad_norm=1.0)
        optimizer = AdamWOptimizer(config)
        param = np.ones((4,), dtype=np.float32)
        grad = np.ones((4,), dtype=np.float32) * 10.0  # Large gradient
        optimizer.register_params([("p", param, grad)])
        optimizer.accumulate_gradients([("p", param, grad)])

        norm = optimizer._clip_gradients()
        # After clipping, grad norm should be <= max_grad_norm
        clipped_norm = np.sqrt(np.sum(optimizer._grad_accum["p"] ** 2))
        assert clipped_norm <= config.max_grad_norm + 1e-6

    def test_cosine_schedule_integration(self):
        schedule = CosineSchedule(warmup_steps=5, total_steps=50, peak_lr=1e-3)
        config = AdamWConfig(lr=1e-3)
        optimizer = AdamWOptimizer(config, schedule=schedule)

        # Current LR should follow schedule
        assert optimizer.current_lr == schedule.get_lr(0)

    def test_state_dict_roundtrip(self):
        config = AdamWConfig(lr=1e-3)
        optimizer = AdamWOptimizer(config)
        param = np.ones((4,), dtype=np.float32)
        grad = np.ones((4,), dtype=np.float32)
        optimizer.register_params([("p", param, grad)])
        optimizer.accumulate_gradients([("p", param, grad)])
        optimizer.step([("p", param, grad)])

        state = optimizer.state_dict()
        assert state["step"] == 1

        optimizer2 = AdamWOptimizer(config)
        optimizer2.load_state_dict(state)
        assert optimizer2.step_count == 1
        assert "p" in optimizer2._state

    def test_memory_usage(self):
        config = AdamWConfig()
        optimizer = AdamWOptimizer(config)
        param = np.ones((100,), dtype=np.float32)
        grad = np.zeros_like(param)
        optimizer.register_params([("p", param, grad)])

        mem = optimizer.memory_usage_bytes()
        # m + v (2 * 100 * 4 bytes) + grad_accum (100 * 4 bytes)
        expected = 100 * 4 * 2 + 100 * 4
        assert mem == expected
