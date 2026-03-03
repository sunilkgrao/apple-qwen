"""Tests for ane_train.model.qwen_model and ane_train.model.layers.

Tests DecoderLayer, Qwen35Model, Qwen35ForCausalLM assembly,
forward pass shapes, and the common layers (RMSNorm, RotaryEmbedding,
Embedding, LinearLayer, LMHead, DepthwiseConv1d).
"""

import numpy as np
import pytest

from ane_train.model.config import Qwen35Config
from ane_train.model.layers import (
    DepthwiseConv1d,
    Embedding,
    LinearLayer,
    LMHead,
    RMSNorm,
    RotaryEmbedding,
    l2_normalize,
    sigmoid,
    silu,
    softplus,
)
from ane_train.model.qwen_model import DecoderLayer, Qwen35ForCausalLM, Qwen35Model


class TestRMSNorm:
    """Test RMSNorm layer."""

    def test_output_shape(self):
        norm = RMSNorm(dim=32)
        x = np.random.randn(4, 32).astype(np.float32)
        out = norm(x)
        assert out.shape == x.shape

    def test_normalization(self):
        """Output RMS should be approximately 1 (times weight)."""
        norm = RMSNorm(dim=64)
        x = np.random.randn(8, 64).astype(np.float32) * 10
        out = norm(x)
        rms = np.sqrt(np.mean(out * out, axis=-1))
        np.testing.assert_allclose(rms, 1.0, atol=0.01)

    def test_weight_scaling(self):
        norm = RMSNorm(dim=4)
        norm.weight = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
        x = np.ones((1, 4), dtype=np.float32)
        out = norm(x)
        np.testing.assert_allclose(out, 2.0, atol=1e-5)


class TestRotaryEmbedding:
    """Test rotary position embeddings."""

    def test_output_shape(self):
        rope = RotaryEmbedding(head_dim=16, rotary_dim=8)
        x = np.random.randn(4, 2, 16).astype(np.float32)
        positions = np.arange(4, dtype=np.int64)
        out = rope(x, positions)
        assert out.shape == x.shape

    def test_non_rotated_dims_unchanged(self):
        """Dimensions beyond rotary_dim should be unchanged."""
        rope = RotaryEmbedding(head_dim=16, rotary_dim=8)
        x = np.random.randn(4, 2, 16).astype(np.float32)
        positions = np.arange(4, dtype=np.int64)
        out = rope(x, positions)
        np.testing.assert_array_equal(out[..., 8:], x[..., 8:])

    def test_position_zero_identity(self):
        """At position 0, rotation should be identity (cos=1, sin=0)."""
        rope = RotaryEmbedding(head_dim=8, rotary_dim=8)
        x = np.random.randn(1, 2, 8).astype(np.float32)
        positions = np.array([0], dtype=np.int64)
        out = rope(x, positions)
        np.testing.assert_allclose(out, x, atol=1e-6)

    def test_cache_extension(self):
        """Accessing positions beyond cache should auto-extend."""
        rope = RotaryEmbedding(head_dim=8, rotary_dim=4, max_seq_len=10)
        x = np.random.randn(1, 1, 8).astype(np.float32)
        positions = np.array([15], dtype=np.int64)
        out = rope(x, positions)
        assert out.shape == x.shape


class TestActivations:
    """Test activation functions."""

    def test_silu(self):
        x = np.array([0.0, 1.0, -1.0], dtype=np.float32)
        out = silu(x)
        assert out[0] == pytest.approx(0.0, abs=1e-6)
        assert out[1] > 0
        assert out[2] < 0

    def test_sigmoid(self):
        x = np.array([0.0, 100.0, -100.0], dtype=np.float32)
        out = sigmoid(x)
        assert out[0] == pytest.approx(0.5, abs=1e-6)
        assert out[1] == pytest.approx(1.0, abs=1e-5)
        assert out[2] == pytest.approx(0.0, abs=1e-5)

    def test_softplus(self):
        x = np.array([0.0, 30.0, -10.0], dtype=np.float32)
        out = softplus(x)
        assert out[0] == pytest.approx(np.log(2), abs=1e-5)
        assert out[1] == pytest.approx(30.0, abs=0.1)  # Large x -> x
        assert out[2] > 0

    def test_l2_normalize(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        out = l2_normalize(x)
        np.testing.assert_allclose(out, [[0.6, 0.8]], atol=1e-6)


class TestEmbedding:
    """Test token embedding."""

    def test_output_shape(self):
        emb = Embedding(vocab_size=100, embed_dim=32)
        ids = np.array([[0, 1, 2, 3]], dtype=np.int64)
        out = emb(ids)
        assert out.shape == (1, 4, 32)

    def test_lookup_correctness(self):
        emb = Embedding(vocab_size=10, embed_dim=4)
        ids = np.array([[2]], dtype=np.int64)
        out = emb(ids)
        np.testing.assert_array_equal(out[0, 0], emb.weight[2])


class TestLinearLayer:
    """Test dense linear projection."""

    def test_output_shape(self):
        linear = LinearLayer(16, 32)
        x = np.random.randn(4, 16).astype(np.float32)
        out = linear(x)
        assert out.shape == (4, 32)

    def test_no_bias_default(self):
        linear = LinearLayer(16, 32)
        assert linear.bias is None

    def test_with_bias(self):
        linear = LinearLayer(16, 32, bias=True)
        assert linear.bias is not None
        x = np.random.randn(4, 16).astype(np.float32)
        out = linear(x)
        assert out.shape == (4, 32)

    def test_batched(self):
        linear = LinearLayer(8, 16)
        x = np.random.randn(2, 4, 8).astype(np.float32)
        out = linear(x)
        assert out.shape == (2, 4, 16)


class TestLMHead:
    """Test language model head."""

    def test_output_shape(self):
        lm_head = LMHead(hidden_size=32, vocab_size=100)
        x = np.random.randn(1, 4, 32).astype(np.float32)
        logits = lm_head(x)
        assert logits.shape == (1, 4, 100)

    def test_tied_weights(self):
        weight = np.random.randn(100, 32).astype(np.float32)
        lm_head = LMHead(hidden_size=32, vocab_size=100, tied_weight=weight)
        assert lm_head.weight is weight


class TestDepthwiseConv1d:
    """Test causal depthwise 1D convolution."""

    def test_output_shape(self):
        conv = DepthwiseConv1d(channels=16, kernel_size=4)
        x = np.random.randn(1, 8, 16).astype(np.float32)
        out, state = conv(x)
        assert out.shape == (1, 8, 16)
        assert state.shape == (1, 16, 3)  # kernel_size - 1

    def test_causal(self):
        """Output at time t should not depend on future inputs."""
        conv = DepthwiseConv1d(channels=4, kernel_size=3)
        x = np.random.randn(1, 6, 4).astype(np.float32)
        out_full, _ = conv(x)
        out_prefix, _ = conv(x[:, :3])
        # First 3 outputs should match
        np.testing.assert_allclose(out_full[:, :3], out_prefix, atol=1e-6)

    def test_with_conv_state(self):
        """Providing conv_state should give same results as full sequence."""
        conv = DepthwiseConv1d(channels=4, kernel_size=3)
        x = np.random.randn(1, 6, 4).astype(np.float32)

        # Full pass
        out_full, _ = conv(x)

        # Two-step pass
        out1, state1 = conv(x[:, :3])
        out2, state2 = conv(x[:, 3:], conv_state=state1)

        combined = np.concatenate([out1, out2], axis=1)
        np.testing.assert_allclose(out_full, combined, atol=1e-6)


class TestDecoderLayer:
    """Test single decoder layer."""

    def test_linear_attention_layer(self, small_config):
        layer = DecoderLayer(small_config, layer_idx=0)
        assert layer.layer_type == "linear_attention"
        assert layer.delta_net is not None
        assert layer.attention is None

    def test_full_attention_layer(self, small_config):
        layer = DecoderLayer(small_config, layer_idx=3)
        assert layer.layer_type == "full_attention"
        assert layer.attention is not None
        assert layer.delta_net is None

    def test_forward_shape(self, small_config):
        layer = DecoderLayer(small_config, layer_idx=0)
        batch, seq = 1, 4
        hidden = np.random.randn(batch, seq, small_config.hidden_size).astype(np.float32)
        positions = np.arange(seq, dtype=np.int64)

        out, aux_loss, ds, kv = layer(hidden, positions)
        assert out.shape == (batch, seq, small_config.hidden_size)
        assert isinstance(aux_loss, float)


class TestQwen35Model:
    """Test full model assembly (without LM head)."""

    def test_init(self, tiny_config):
        model = Qwen35Model(tiny_config)
        assert len(model.layers) == tiny_config.num_hidden_layers
        assert model.embed is not None
        assert model.final_norm is not None

    def test_forward_shape(self, tiny_config):
        model = Qwen35Model(tiny_config)
        batch, seq = 1, 4
        input_ids = np.random.randint(0, tiny_config.vocab_size, (batch, seq)).astype(np.int32)

        hidden, aux_loss, delta_states, kv_caches = model(input_ids)
        assert hidden.shape == (batch, seq, tiny_config.hidden_size)
        assert isinstance(aux_loss, float)
        assert len(delta_states) == tiny_config.num_hidden_layers
        assert len(kv_caches) == tiny_config.num_hidden_layers


class TestQwen35ForCausalLM:
    """Test full model with LM head."""

    def test_forward_logits_shape(self, tiny_config):
        model = Qwen35ForCausalLM(tiny_config)
        batch, seq = 1, 4
        input_ids = np.random.randint(0, tiny_config.vocab_size, (batch, seq)).astype(np.int32)

        logits, aux_loss, delta_states, kv_caches = model(input_ids)
        assert logits.shape == (batch, seq, tiny_config.vocab_size)

    def test_tied_embeddings(self, tiny_config):
        config = Qwen35Config(
            hidden_size=tiny_config.hidden_size,
            num_hidden_layers=1,
            vocab_size=tiny_config.vocab_size,
            max_position_embeddings=64,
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
            tie_word_embeddings=True,
            layer_types=["linear_attention"],
        )
        model = Qwen35ForCausalLM(config)
        assert model.lm_head.weight is model.model.embed.weight

    def test_get_all_mil_ops(self, tiny_config):
        model = Qwen35ForCausalLM(tiny_config)
        ops = model.get_all_mil_ops()
        assert len(ops) > 0
        # Should have ops from DeltaNet/attention + MoE for each layer
        assert all("op" in op or "note" in op for op in ops)

    def test_count_parameters(self, tiny_config):
        model = Qwen35ForCausalLM(tiny_config)
        total = model.count_parameters()
        assert total > 0

    def test_count_active_parameters(self, tiny_config):
        model = Qwen35ForCausalLM(tiny_config)
        active = model.count_active_parameters()
        assert active > 0
