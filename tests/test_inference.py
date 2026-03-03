"""Tests for ane_train.inference (engine, kv_cache, generation).

Tests layer_type routing, InferenceConfig, KVCacheLayer paging,
RecurrentStateLayer, HybridCache, generation strategies (greedy,
top-k, top-p), and penalty functions.
"""

import numpy as np
import pytest

from ane_train.inference.engine import InferenceConfig, _LayerKernels, layer_type
from ane_train.inference.generation import (
    GenerationConfig,
    _apply_presence_penalty,
    _apply_repetition_penalty,
    _softmax,
    greedy_decode,
    sample_top_k,
    sample_top_p,
)
from ane_train.inference.kv_cache import (
    HybridCache,
    KVCacheLayer,
    RecurrentStateLayer,
)


class TestLayerType:
    """Test layer type routing function."""

    def test_deltanet_layers(self):
        """First 3 in each block of 4 should be deltanet."""
        assert layer_type(0) == "deltanet"
        assert layer_type(1) == "deltanet"
        assert layer_type(2) == "deltanet"
        assert layer_type(4) == "deltanet"
        assert layer_type(5) == "deltanet"

    def test_attention_layers(self):
        """Every 4th layer (0-indexed: 3, 7, 11, ...) should be attention."""
        assert layer_type(3) == "attention"
        assert layer_type(7) == "attention"
        assert layer_type(11) == "attention"
        assert layer_type(39) == "attention"

    def test_full_40_layers(self):
        """30 deltanet + 10 attention."""
        types = [layer_type(i) for i in range(40)]
        assert types.count("deltanet") == 30
        assert types.count("attention") == 10


class TestInferenceConfig:
    """Test inference configuration."""

    def test_defaults(self):
        config = InferenceConfig(model_path="/tmp/model")
        assert config.use_ane is True
        assert config.quantization is None
        assert config.prefill_chunk_size == 512

    def test_custom_values(self):
        config = InferenceConfig(
            model_path="/tmp/model",
            quantization="q4",
            use_ane=False,
            max_seq_len=1024,
        )
        assert config.quantization == "q4"
        assert config.use_ane is False
        assert config.max_seq_len == 1024


class TestLayerKernels:
    """Test _LayerKernels dataclass."""

    def test_init(self):
        lk = _LayerKernels(layer_idx=0, layer_kind="deltanet")
        assert lk.layer_idx == 0
        assert lk.layer_kind == "deltanet"
        assert lk.qkv_kernel is None
        assert lk.expert_kernels == []


class TestKVCacheLayer:
    """Test paged KV cache for attention layers."""

    def test_init(self):
        cache = KVCacheLayer(
            layer_idx=0, max_seq_len=1024,
            num_kv_heads=2, head_dim=16, page_size=256,
        )
        assert cache._length == 0
        assert cache.memory_bytes() == 0  # No pages allocated yet

    def test_update_and_get(self):
        cache = KVCacheLayer(
            layer_idx=0, max_seq_len=512,
            num_kv_heads=2, head_dim=8, page_size=64,
        )
        k = np.random.randn(4, 2, 8).astype(np.float16)
        v = np.random.randn(4, 2, 8).astype(np.float16)

        cache.update(k, v, start_pos=0)
        assert cache._length == 4

        k_out, v_out = cache.get(4)
        assert k_out.shape == (4, 2, 8)
        np.testing.assert_allclose(k_out, k, atol=1e-3)

    def test_append_multiple(self):
        cache = KVCacheLayer(
            layer_idx=0, max_seq_len=128,
            num_kv_heads=1, head_dim=4, page_size=16,
        )
        k1 = np.ones((3, 1, 4), dtype=np.float16)
        v1 = np.ones((3, 1, 4), dtype=np.float16) * 2
        cache.update(k1, v1, start_pos=0)

        k2 = np.ones((2, 1, 4), dtype=np.float16) * 3
        v2 = np.ones((2, 1, 4), dtype=np.float16) * 4
        cache.update(k2, v2, start_pos=3)

        assert cache._length == 5
        k_out, v_out = cache.get(5)
        np.testing.assert_allclose(k_out[:3], k1, atol=1e-3)
        np.testing.assert_allclose(k_out[3:], k2, atol=1e-3)

    def test_lazy_page_allocation(self):
        cache = KVCacheLayer(
            layer_idx=0, max_seq_len=1024,
            num_kv_heads=2, head_dim=16, page_size=256,
        )
        assert cache.memory_bytes() == 0

        k = np.zeros((1, 2, 16), dtype=np.float16)
        v = np.zeros((1, 2, 16), dtype=np.float16)
        cache.update(k, v, start_pos=0)
        assert cache.memory_bytes() > 0

    def test_reset(self):
        cache = KVCacheLayer(
            layer_idx=0, max_seq_len=128,
            num_kv_heads=1, head_dim=4, page_size=16,
        )
        k = np.zeros((4, 1, 4), dtype=np.float16)
        v = np.zeros((4, 1, 4), dtype=np.float16)
        cache.update(k, v, start_pos=0)
        assert cache._length == 4

        cache.reset()
        assert cache._length == 0
        assert cache.memory_bytes() == 0


class TestRecurrentStateLayer:
    """Test recurrent state for DeltaNet layers."""

    def test_init(self):
        state = RecurrentStateLayer(layer_idx=0, num_qk_heads=4, head_dim=16)
        assert state.get_state().shape == (4, 16, 16)
        assert np.all(state.get_state() == 0)

    def test_set_and_get_state(self):
        state = RecurrentStateLayer(layer_idx=0, num_qk_heads=2, head_dim=8)
        new_state = np.random.randn(2, 8, 8).astype(np.float32)
        state.set_state(new_state)
        np.testing.assert_array_equal(state.get_state(), new_state)

    def test_reset(self):
        state = RecurrentStateLayer(layer_idx=0, num_qk_heads=2, head_dim=8)
        state.set_state(np.ones((2, 8, 8), dtype=np.float32))
        state.reset()
        assert np.all(state.get_state() == 0)

    def test_memory_bytes(self):
        state = RecurrentStateLayer(layer_idx=0, num_qk_heads=4, head_dim=16)
        expected = 4 * 16 * 16 * 4  # float32
        assert state.memory_bytes() == expected

    def test_update_noop(self):
        """update() should be a no-op for compatibility."""
        state = RecurrentStateLayer(layer_idx=0, num_qk_heads=2, head_dim=4)
        state.update(np.zeros((1, 2, 4)), np.zeros((1, 2, 4)), start_pos=0)
        assert np.all(state.get_state() == 0)

    def test_get_returns_empty(self):
        """get() returns empty arrays for recurrent state (not applicable)."""
        state = RecurrentStateLayer(layer_idx=0, num_qk_heads=2, head_dim=4)
        k, v = state.get(10)
        assert k.size == 0
        assert v.size == 0


class TestHybridCache:
    """Test hybrid cache managing both KV and recurrent caches."""

    def test_layer_assignment(self):
        """Layers 0-2 should be recurrent (deltanet), layer 3 should be KV (attention)."""
        cache = HybridCache(
            num_layers=4, max_seq_len=128,
            num_kv_heads=2, attn_head_dim=16,
            deltanet_v_heads=4, deltanet_qk_heads=2,
            deltanet_head_dim=8,
        )
        # First 3 are deltanet -> RecurrentStateLayer
        assert isinstance(cache.get_layer(0), RecurrentStateLayer)
        assert isinstance(cache.get_layer(1), RecurrentStateLayer)
        assert isinstance(cache.get_layer(2), RecurrentStateLayer)
        # 4th is attention -> KVCacheLayer
        assert isinstance(cache.get_layer(3), KVCacheLayer)

    def test_reset_all(self):
        cache = HybridCache(
            num_layers=4, max_seq_len=128,
            num_kv_heads=2, attn_head_dim=16,
            deltanet_v_heads=4, deltanet_qk_heads=2,
            deltanet_head_dim=8,
        )
        # Modify some state
        recurrent = cache.get_layer(0)
        recurrent.set_state(np.ones_like(recurrent.get_state()))

        cache.reset()
        assert np.all(cache.get_layer(0).get_state() == 0)

    def test_memory_breakdown(self):
        cache = HybridCache(
            num_layers=4, max_seq_len=128,
            num_kv_heads=2, attn_head_dim=16,
            deltanet_v_heads=4, deltanet_qk_heads=2,
            deltanet_head_dim=8,
        )
        breakdown = cache.memory_breakdown()
        assert "kv_cache_bytes" in breakdown
        assert "recurrent_state_bytes" in breakdown
        assert "total_bytes" in breakdown
        assert breakdown["kv_cache_layers"] == 1
        assert breakdown["recurrent_state_layers"] == 3

    def test_recurrent_state_much_smaller(self):
        """Recurrent state should be much smaller than KV cache."""
        cache = HybridCache(
            num_layers=4, max_seq_len=1024,
            num_kv_heads=2, attn_head_dim=256,
            deltanet_v_heads=32, deltanet_qk_heads=16,
            deltanet_head_dim=128,
        )
        breakdown = cache.memory_breakdown()
        # KV cache is 0 until data is written, recurrent is fixed
        recurrent_bytes = breakdown["recurrent_state_bytes"]
        assert recurrent_bytes > 0
        # 3 layers * 16 * 128 * 128 * 4 bytes = ~3 MB
        expected_recurrent = 3 * 16 * 128 * 128 * 4
        assert recurrent_bytes == expected_recurrent


class TestGreedyDecode:
    """Test greedy decoding."""

    def test_selects_max(self):
        logits = np.array([1.0, 5.0, 3.0, 2.0])
        assert greedy_decode(logits) == 1

    def test_tie_breaking(self):
        logits = np.array([5.0, 5.0, 1.0])
        result = greedy_decode(logits)
        assert result in [0, 1]


class TestSampleTopK:
    """Test top-k sampling."""

    def test_returns_valid_index(self):
        logits = np.random.randn(100).astype(np.float32)
        rng = np.random.default_rng(42)
        token = sample_top_k(logits, k=10, rng=rng)
        assert 0 <= token < 100

    def test_k_equals_1_is_greedy(self):
        logits = np.array([1.0, 10.0, 3.0])
        rng = np.random.default_rng(42)
        token = sample_top_k(logits, k=1, temperature=1.0, rng=rng)
        assert token == 1

    def test_temperature_effect(self):
        """Low temperature should concentrate probability on top token."""
        logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        rng = np.random.default_rng(42)
        counts = np.zeros(3)
        for _ in range(1000):
            token = sample_top_k(logits, k=3, temperature=0.01, rng=rng)
            counts[token] += 1
        # Token 2 (highest logit) should dominate
        assert counts[2] > 900


class TestSampleTopP:
    """Test nucleus (top-p) sampling."""

    def test_returns_valid_index(self):
        logits = np.random.randn(100).astype(np.float32)
        rng = np.random.default_rng(42)
        token = sample_top_p(logits, p=0.9, rng=rng)
        assert 0 <= token < 100

    def test_p_1_includes_all(self):
        logits = np.ones(5, dtype=np.float32)
        rng = np.random.default_rng(42)
        tokens = set()
        for _ in range(500):
            tokens.add(sample_top_p(logits, p=1.0, rng=rng))
        # With uniform logits and p=1.0, all tokens should appear
        assert len(tokens) == 5

    def test_low_p_concentrates(self):
        """Very low p should only select the top token(s)."""
        logits = np.array([1.0, 2.0, 100.0], dtype=np.float32)
        rng = np.random.default_rng(42)
        counts = np.zeros(3)
        for _ in range(100):
            token = sample_top_p(logits, p=0.01, rng=rng)
            counts[token] += 1
        assert counts[2] == 100  # Token 2 has overwhelming probability


class TestRepetitionPenalty:
    """Test repetition penalty application."""

    def test_no_penalty(self):
        logits = np.array([1.0, 2.0, 3.0])
        result = _apply_repetition_penalty(logits, [0, 1], 1.0)
        np.testing.assert_array_equal(result, logits)

    def test_positive_logits_reduced(self):
        logits = np.array([4.0, 2.0, 1.0])
        result = _apply_repetition_penalty(logits, [0], 2.0)
        assert result[0] == 2.0  # 4.0 / 2.0
        assert result[1] == 2.0  # Unchanged
        assert result[2] == 1.0  # Unchanged

    def test_negative_logits_multiplied(self):
        logits = np.array([-2.0, 1.0])
        result = _apply_repetition_penalty(logits, [0], 2.0)
        assert result[0] == -4.0  # -2.0 * 2.0

    def test_empty_generated(self):
        logits = np.array([1.0, 2.0])
        result = _apply_repetition_penalty(logits, [], 2.0)
        np.testing.assert_array_equal(result, logits)


class TestPresencePenalty:
    """Test presence penalty application."""

    def test_no_penalty(self):
        logits = np.array([1.0, 2.0, 3.0])
        result = _apply_presence_penalty(logits, [0, 1], 0.0)
        np.testing.assert_array_equal(result, logits)

    def test_penalty_subtracted(self):
        logits = np.array([4.0, 2.0, 1.0])
        result = _apply_presence_penalty(logits, [0], 1.0)
        assert result[0] == 3.0  # 4.0 - 1.0
        assert result[1] == 2.0  # Unchanged
        assert result[2] == 1.0  # Unchanged

    def test_duplicate_ids(self):
        """Duplicate IDs should only penalize once."""
        logits = np.array([4.0, 2.0])
        result = _apply_presence_penalty(logits, [0, 0, 0], 1.0)
        assert result[0] == 3.0  # 4.0 - 1.0, not 4.0 - 3.0


class TestSoftmax:
    """Test internal softmax helper."""

    def test_sums_to_one(self):
        logits = np.random.randn(10).astype(np.float32)
        probs = _softmax(logits)
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)

    def test_numerical_stability(self):
        logits = np.array([1000.0, 1001.0, 999.0])
        probs = _softmax(logits)
        assert np.all(np.isfinite(probs))


class TestGenerationConfig:
    """Test generation configuration."""

    def test_defaults(self):
        config = GenerationConfig()
        assert config.max_new_tokens == 2048
        assert config.temperature == 0.7
        assert config.do_sample is True

    def test_custom(self):
        config = GenerationConfig(
            max_new_tokens=100, temperature=0.0, do_sample=False,
        )
        assert config.max_new_tokens == 100
        assert config.do_sample is False
