"""Tests for ane_train.model.attention.

Tests KVCache update/retrieval, FullAttention forward pass shapes,
GQA mechanics, RoPE application, output gating, and MIL op generation.
"""

import numpy as np
import pytest

from ane_train.model.attention import FullAttention, KVCache
from ane_train.model.config import Qwen35Config


@pytest.fixture
def attn_config():
    """Small config for attention tests."""
    return Qwen35Config(
        hidden_size=64,
        num_hidden_layers=1,
        vocab_size=64,
        max_position_embeddings=128,
        num_attention_heads=4,
        num_key_value_heads=2,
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
        layer_types=["full_attention"],
    )


class TestKVCache:
    """Test the KV cache for attention layers."""

    def test_init(self):
        cache = KVCache(batch_size=1, num_kv_heads=2, head_dim=16, max_len=128)
        assert cache.seq_len == 0
        assert cache.key_cache.shape == (1, 2, 128, 16)
        assert cache.value_cache.shape == (1, 2, 128, 16)

    def test_update_and_retrieve(self):
        cache = KVCache(batch_size=1, num_kv_heads=2, head_dim=16, max_len=128)
        k = np.random.randn(1, 2, 4, 16).astype(np.float32)
        v = np.random.randn(1, 2, 4, 16).astype(np.float32)

        k_out, v_out = cache.update(k, v)
        assert cache.seq_len == 4
        assert k_out.shape == (1, 2, 4, 16)
        assert v_out.shape == (1, 2, 4, 16)
        np.testing.assert_array_equal(k_out, k)
        np.testing.assert_array_equal(v_out, v)

    def test_update_appends(self):
        cache = KVCache(batch_size=1, num_kv_heads=2, head_dim=8, max_len=64)
        k1 = np.ones((1, 2, 3, 8), dtype=np.float32)
        v1 = np.ones((1, 2, 3, 8), dtype=np.float32) * 2

        cache.update(k1, v1)
        assert cache.seq_len == 3

        k2 = np.ones((1, 2, 2, 8), dtype=np.float32) * 3
        v2 = np.ones((1, 2, 2, 8), dtype=np.float32) * 4
        k_out, v_out = cache.update(k2, v2)

        assert cache.seq_len == 5
        assert k_out.shape == (1, 2, 5, 8)
        # First 3 should be from k1, last 2 from k2
        np.testing.assert_array_equal(k_out[:, :, :3, :], k1)
        np.testing.assert_array_equal(k_out[:, :, 3:5, :], k2)


class TestFullAttention:
    """Test FullAttention layer."""

    def test_init(self, attn_config):
        attn = FullAttention(attn_config, layer_idx=0)
        assert attn.num_heads == 4
        assert attn.num_kv_heads == 2
        assert attn.head_dim == 16
        assert attn.num_kv_groups == 2
        assert attn.rotary_dim == 4  # 16 * 0.25

    def test_forward_output_shape(self, attn_config):
        """Forward should produce [batch, seq, hidden_size]."""
        attn = FullAttention(attn_config, layer_idx=0)
        batch, seq = 1, 4
        hidden = np.random.randn(batch, seq, attn_config.hidden_size).astype(np.float32)
        positions = np.arange(seq, dtype=np.int64)

        output, kv_cache = attn(hidden, positions)
        assert output.shape == (batch, seq, attn_config.hidden_size)
        assert kv_cache is None  # No cache passed in

    def test_forward_with_kv_cache(self, attn_config):
        """Forward with KV cache should update cache seq_len."""
        attn = FullAttention(attn_config, layer_idx=0)
        batch, seq = 1, 4
        kv_cache = KVCache(batch, attn.num_kv_heads, attn.head_dim, max_len=64)
        hidden = np.random.randn(batch, seq, attn_config.hidden_size).astype(np.float32)
        positions = np.arange(seq, dtype=np.int64)

        output, kv_out = attn(hidden, positions, kv_cache=kv_cache)
        assert output.shape == (batch, seq, attn_config.hidden_size)
        assert kv_out is kv_cache
        assert kv_cache.seq_len == seq

    def test_autoregressive_decode(self, attn_config):
        """Simulate autoregressive decode: prefill then single-token steps."""
        attn = FullAttention(attn_config, layer_idx=0)
        batch = 1
        kv_cache = KVCache(batch, attn.num_kv_heads, attn.head_dim, max_len=64)

        # Prefill 4 tokens
        hidden = np.random.randn(batch, 4, attn_config.hidden_size).astype(np.float32)
        positions = np.arange(4, dtype=np.int64)
        out1, _ = attn(hidden, positions, kv_cache=kv_cache)
        assert kv_cache.seq_len == 4

        # Decode single token
        hidden2 = np.random.randn(batch, 1, attn_config.hidden_size).astype(np.float32)
        positions2 = np.array([4], dtype=np.int64)
        out2, _ = attn(hidden2, positions2, kv_cache=kv_cache)
        assert out2.shape == (batch, 1, attn_config.hidden_size)
        assert kv_cache.seq_len == 5

    def test_causal_masking(self, attn_config):
        """With causal masking, output at position t should not depend on t+1."""
        attn = FullAttention(attn_config, layer_idx=0)
        batch, seq = 1, 4
        hidden = np.random.randn(batch, seq, attn_config.hidden_size).astype(np.float32)
        positions = np.arange(seq, dtype=np.int64)

        # Run full sequence
        out_full, _ = attn(hidden, positions)

        # Run only first 2 tokens
        out_prefix, _ = attn(hidden[:, :2], positions[:2])

        # First 2 outputs should be the same (causal = no future leakage)
        np.testing.assert_allclose(
            out_full[:, :2], out_prefix, atol=1e-5, rtol=1e-5,
        )

    def test_get_mil_ops(self, attn_config):
        """get_mil_ops should return correct ops list."""
        attn = FullAttention(attn_config, layer_idx=3)
        ops = attn.get_mil_ops()

        assert len(ops) == 7
        op_names = [op["name"] for op in ops]
        assert "layer3_attn_q" in op_names
        assert "layer3_attn_k" in op_names
        assert "layer3_attn_v" in op_names
        assert "layer3_attn_qk" in op_names
        assert "layer3_attn_softmax" in op_names
        assert "layer3_attn_sv" in op_names
        assert "layer3_attn_out" in op_names
