"""Tests for ane_train.core.mil_compiler.

Tests the MIL program builder, weight blob format, and convenience
functions for building conv/matmul/attention programs.
"""

import struct

import numpy as np
import pytest

from ane_train.core.mil_compiler import (
    DType,
    MILProgram,
    MILVar,
    build_conv_program,
    build_fused_qkv_program,
    build_matmul_program,
    build_single_weight_blob,
    build_weight_blob,
)


class TestWeightBlob:
    """Test weight blob binary format."""

    def test_single_weight_blob(self):
        """build_single_weight_blob should produce valid blob with correct offset."""
        w = np.random.randn(4, 8).astype(np.float32)
        blob, offset = build_single_weight_blob(w)

        # Global header is 64 bytes, chunk header is 64 bytes
        # So data starts at 64 + 64 = 128
        assert offset == 128

        # Check global header magic bytes
        assert blob[0] == 0x01
        assert blob[4] == 0x02

        # Check chunk header magic
        assert blob[64:68] == b"\xEF\xBE\xAD\xDE"
        assert blob[68] == 0x01

        # Check data size in chunk header
        data_size = struct.unpack_from("<I", blob, 72)[0]
        expected_size = 4 * 8 * 2  # fp16: 4*8 elements * 2 bytes
        assert data_size == expected_size

    def test_multi_weight_blob(self):
        """build_weight_blob with multiple arrays should have correct offsets."""
        w1 = np.ones((2, 3), dtype=np.float32)
        w2 = np.ones((4, 5), dtype=np.float32)
        blob, offsets = build_weight_blob([w1, w2])

        assert len(offsets) == 2
        # First offset: 64 (global) + 64 (chunk1 header) = 128
        assert offsets[0] == 128
        # Second offset: after first chunk's data
        w1_bytes = 2 * 3 * 2  # fp16
        expected_offset2 = 128 + w1_bytes + 64  # data1 + chunk2 header
        assert offsets[1] == expected_offset2

    def test_weight_blob_fp16_conversion(self):
        """Weights should be stored as fp16 in the blob."""
        w = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        blob, offset = build_single_weight_blob(w)

        # Extract fp16 data from blob
        fp16_bytes = blob[offset : offset + 4 * 2]  # 4 elements * 2 bytes
        recovered = np.frombuffer(fp16_bytes, dtype=np.float16)
        np.testing.assert_allclose(recovered, [1.0, 2.0, 3.0, 4.0], rtol=1e-3)

    def test_empty_weights_list_raises(self):
        """build_weight_blob with empty list should raise ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            build_weight_blob([])


class TestMILProgram:
    """Test the MIL program builder."""

    def test_basic_program(self):
        """Build a simple cast -> conv -> cast program."""
        prog = MILProgram()
        x = prog.input("x", DType.FP32, (1, 4, 1, 8))
        x16 = prog.cast(x, DType.FP16)
        w = prog.const_blobfile("W", DType.FP16, (8, 4, 1, 1), offset=128)
        y = prog.conv(x16, w)
        y32 = prog.cast(y, DType.FP32)
        prog.set_outputs([y32])
        text = prog.build()

        assert "program(1.3)" in text
        assert "func main<ios18>" in text
        assert "tensor<fp32, [1, 4, 1, 8]> x" in text
        assert "BLOBFILE" in text
        assert "conv(" in text

    def test_no_outputs_raises(self):
        """build() without set_outputs should raise ValueError."""
        prog = MILProgram()
        prog.input("x", DType.FP32, (1, 4, 1, 8))
        with pytest.raises(ValueError, match="No outputs"):
            prog.build()

    def test_milvar_type_str(self):
        """MILVar.type_str should format correctly."""
        v = MILVar(name="test", dtype=DType.FP16, shape=(1, 256, 1, 64))
        assert v.type_str == "tensor<fp16, [1, 256, 1, 64]>"

    def test_cast_operation(self):
        """Test cast op generation."""
        prog = MILProgram()
        x = prog.input("x", DType.FP32, (1, 4, 1, 8))
        y = prog.cast(x, DType.FP16, name="y")
        assert y.dtype == DType.FP16
        assert y.shape == x.shape
        prog.set_outputs([y])
        text = prog.build()
        assert "cast(" in text

    def test_add_mul_sub(self):
        """Test element-wise arithmetic ops."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        y = prog.input("y", DType.FP16, (1, 4, 1, 8))
        a = prog.add(x, y)
        m = prog.mul(x, y)
        s = prog.sub(x, y)
        prog.set_outputs([a, m, s])
        text = prog.build()
        assert "add(" in text
        assert "mul(" in text
        assert "sub(" in text

    def test_activations(self):
        """Test relu, gelu, silu, sigmoid operations."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        r = prog.relu(x)
        g = prog.gelu(x)
        s = prog.silu(x)
        sig = prog.sigmoid(x)
        prog.set_outputs([r, g, s, sig])
        text = prog.build()
        assert "relu(" in text
        assert "gelu(" in text
        assert "silu(" in text
        assert "sigmoid(" in text

    def test_softmax(self):
        """Test softmax op with axis."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        y = prog.softmax(x, axis=-1)
        prog.set_outputs([y])
        text = prog.build()
        assert "softmax(" in text

    def test_matmul(self):
        """Test matmul with transpose flags."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 8))
        w = prog.input("w", DType.FP16, (1, 16, 4))
        y = prog.matmul(w, x, name="mm")
        assert y.shape == (1, 16, 8)
        prog.set_outputs([y])
        text = prog.build()
        assert "matmul(" in text

    def test_transpose(self):
        """Test transpose / permute."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        y = prog.transpose(x, [0, 3, 2, 1])
        assert y.shape == (1, 8, 1, 4)
        prog.set_outputs([y])
        text = prog.build()
        assert "transpose(" in text

    def test_reshape(self):
        """Test reshape operation."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        y = prog.reshape(x, (1, 32))
        assert y.shape == (1, 32)
        prog.set_outputs([y])
        text = prog.build()
        assert "reshape(" in text

    def test_concat(self):
        """Test concat along axis."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        y = prog.input("y", DType.FP16, (1, 2, 1, 8))
        z = prog.concat([x, y], axis=1)
        assert z.shape == (1, 6, 1, 8)
        prog.set_outputs([z])
        text = prog.build()
        assert "concat(" in text

    def test_split(self):
        """Test split into equal parts."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 8, 1, 4))
        parts = prog.split(x, num_splits=2, axis=1)
        assert len(parts) == 2
        assert parts[0].shape == (1, 4, 1, 4)
        prog.set_outputs(parts)
        text = prog.build()
        assert "split(" in text

    def test_reduce_sum_and_mean(self):
        """Test reduce_sum and reduce_mean."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        s = prog.reduce_sum(x, axes=[1], keep_dims=True)
        m = prog.reduce_mean(x, axes=[1], keep_dims=True)
        assert s.shape == (1, 1, 1, 8)
        assert m.shape == (1, 1, 1, 8)
        prog.set_outputs([s, m])
        text = prog.build()
        assert "reduce_sum(" in text
        assert "reduce_mean(" in text

    def test_layer_norm(self):
        """Test layer_norm operation."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        y = prog.layer_norm(x, axes=[1])
        prog.set_outputs([y])
        text = prog.build()
        assert "layer_norm(" in text

    def test_rms_norm(self):
        """Test rms_norm (reduce_mean + rsqrt + mul)."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (1, 4, 1, 8))
        w = prog.const_blobfile("w", DType.FP16, (1, 4, 1, 1), offset=128)
        y = prog.rms_norm(x, w)
        prog.set_outputs([y])
        text = prog.build()
        assert "rsqrt(" in text

    def test_sdpa(self):
        """Test scaled_dot_product_attention."""
        prog = MILProgram()
        q = prog.input("q", DType.FP16, (1, 4, 8, 16))
        k = prog.input("k", DType.FP16, (1, 4, 8, 16))
        v = prog.input("v", DType.FP16, (1, 4, 8, 16))
        y = prog.scaled_dot_product_attention(q, k, v)
        assert y.shape == q.shape
        prog.set_outputs([y])
        text = prog.build()
        assert "scaled_dot_product_attention(" in text

    def test_gather_scatter(self):
        """Test gather and scatter operations."""
        prog = MILProgram()
        x = prog.input("x", DType.FP16, (8, 4))
        idx = prog.const_tensor_int32("idx", (3,), [0, 2, 5])
        g = prog.gather(x, idx, axis=0)
        assert g.shape == (3, 4)
        prog.set_outputs([g])
        text = prog.build()
        assert "gather(" in text

    def test_const_types(self):
        """Test const_string, const_int32, const_bool, const_tensor_fp16."""
        prog = MILProgram()
        prog.const_string("s", "hello")
        prog.const_int32("i", 42)
        prog.const_bool("b", True)
        prog.const_tensor_fp16("t", (2, 2), [1.0, 2.0, 3.0, 4.0])
        x = prog.input("x", DType.FP16, (1, 4))
        prog.set_outputs([x])
        text = prog.build()
        assert 'string("hello")' in text
        assert "int32(42)" in text
        assert "bool(true)" in text


class TestConvenienceFunctions:
    """Test convenience functions for common patterns."""

    def test_build_conv_program(self):
        """Test build_conv_program generates valid MIL."""
        text = build_conv_program(in_ch=16, out_ch=32, spatial=4)
        assert "program(1.3)" in text
        assert "conv(" in text
        assert "cast(" in text
        assert "tensor<fp32, [1, 16, 1, 4]>" in text
        assert "tensor<fp32, [1, 32, 1, 4]>" in text

    def test_build_matmul_program(self):
        """Test build_matmul_program generates valid MIL."""
        text = build_matmul_program(in_ch=8, out_ch=16, spatial=4)
        assert "program(1.3)" in text
        assert "matmul(" in text

    def test_build_fused_qkv_program(self):
        """Test build_fused_qkv_program with 3 output convs."""
        text = build_fused_qkv_program(dim=64, spatial=4, wq_offset=128,
                                        wk_offset=1024, wv_offset=2048)
        assert "program(1.3)" in text
        assert "conv_q" in text
        assert "conv_k" in text
        assert "conv_v" in text
        # Should have 3 outputs (Q, K, V)
        assert "cast_q" in text
        assert "cast_k" in text
        assert "cast_v" in text

    def test_conv_and_weight_blob_compatibility(self):
        """Weight blob offset should match what build_conv_program expects."""
        w = np.random.randn(32, 16).astype(np.float32)
        blob, offset = build_single_weight_blob(w)
        text = build_conv_program(in_ch=16, out_ch=32, spatial=4,
                                   weight_offset=offset)
        assert f"offset = uint64({offset})" in text
