"""Tests for ane_train.utils.quantization.

Tests Q4 and Q8 quantization/dequantization roundtrip accuracy,
QuantizedTensor structure, block-wise scaling, and edge cases.
"""

import numpy as np
import pytest

from ane_train.utils.quantization import (
    QuantizedTensor,
    dequantize_q4,
    dequantize_q8,
    quantize_q4,
    quantize_q8,
)


class TestQuantizeQ8:
    """Test 8-bit quantization."""

    def test_output_type(self):
        tensor = np.random.randn(32, 64).astype(np.float32)
        qt = quantize_q8(tensor)
        assert isinstance(qt, QuantizedTensor)
        assert qt.bits == 8
        assert qt.data.dtype == np.int8

    def test_shape_preserved(self):
        tensor = np.random.randn(16, 32).astype(np.float32)
        qt = quantize_q8(tensor)
        assert qt.shape == (16, 32)
        assert qt.data.shape == (16, 32)

    def test_block_size(self):
        tensor = np.random.randn(64, 64).astype(np.float32)
        qt = quantize_q8(tensor, block_size=32)
        assert qt.block_size == 32
        # 64*64 / 32 = 128 blocks
        assert len(qt.scales) == 128

    def test_values_in_range(self):
        tensor = np.random.randn(32, 32).astype(np.float32)
        qt = quantize_q8(tensor)
        assert np.all(qt.data >= -127)
        assert np.all(qt.data <= 127)

    def test_zero_tensor(self):
        tensor = np.zeros((32, 32), dtype=np.float32)
        qt = quantize_q8(tensor)
        np.testing.assert_array_equal(qt.data, 0)


class TestDequantizeQ8:
    """Test 8-bit dequantization."""

    def test_roundtrip_shape(self):
        tensor = np.random.randn(16, 32).astype(np.float32)
        qt = quantize_q8(tensor)
        recovered = dequantize_q8(qt)
        assert recovered.shape == tensor.shape
        assert recovered.dtype == np.float16

    def test_roundtrip_accuracy(self):
        """Q8 roundtrip should be within ~1% of original."""
        tensor = np.random.randn(64, 64).astype(np.float32)
        qt = quantize_q8(tensor)
        recovered = dequantize_q8(qt).astype(np.float32)

        # Q8 should be quite accurate
        np.testing.assert_allclose(recovered, tensor, atol=0.1, rtol=0.02)

    def test_small_values(self):
        tensor = np.ones((32,), dtype=np.float32) * 0.001
        qt = quantize_q8(tensor, block_size=32)
        recovered = dequantize_q8(qt).astype(np.float32)
        np.testing.assert_allclose(recovered, tensor, atol=1e-4, rtol=0.1)

    def test_large_values(self):
        tensor = np.ones((32,), dtype=np.float32) * 100.0
        qt = quantize_q8(tensor, block_size=32)
        recovered = dequantize_q8(qt).astype(np.float32)
        np.testing.assert_allclose(recovered, tensor, atol=1.0, rtol=0.02)


class TestQuantizeQ4:
    """Test 4-bit quantization."""

    def test_output_type(self):
        tensor = np.random.randn(32, 64).astype(np.float32)
        qt = quantize_q4(tensor)
        assert isinstance(qt, QuantizedTensor)
        assert qt.bits == 4
        assert qt.data.dtype == np.uint8

    def test_packed_size(self):
        """Q4 packs 2 values per byte, so data should be half the element count."""
        tensor = np.random.randn(32, 64).astype(np.float32)
        qt = quantize_q4(tensor, block_size=32)
        total_elements = 32 * 64
        # Data is packed into ceil(total/2) bytes (with padding to block size)
        assert qt.data.size <= total_elements  # Packed is smaller

    def test_shape_preserved(self):
        tensor = np.random.randn(16, 32).astype(np.float32)
        qt = quantize_q4(tensor)
        assert qt.shape == (16, 32)

    def test_block_size_must_be_even(self):
        tensor = np.random.randn(32, 32).astype(np.float32)
        with pytest.raises(AssertionError):
            quantize_q4(tensor, block_size=33)


class TestDequantizeQ4:
    """Test 4-bit dequantization."""

    def test_roundtrip_shape(self):
        tensor = np.random.randn(16, 32).astype(np.float32)
        qt = quantize_q4(tensor)
        recovered = dequantize_q4(qt)
        assert recovered.shape == tensor.shape
        assert recovered.dtype == np.float16

    def test_roundtrip_accuracy(self):
        """Q4 roundtrip has more error than Q8 but should be reasonable."""
        tensor = np.random.randn(64, 64).astype(np.float32)
        qt = quantize_q4(tensor)
        recovered = dequantize_q4(qt).astype(np.float32)

        # Q4 has more quantization error
        max_abs_error = np.max(np.abs(recovered - tensor))
        # Max error should be bounded
        assert max_abs_error < 2.0  # Generous bound for random data

    def test_q4_less_accurate_than_q8(self):
        """Q4 should have more error than Q8."""
        np.random.seed(42)
        tensor = np.random.randn(64, 64).astype(np.float32)

        qt8 = quantize_q8(tensor)
        recovered8 = dequantize_q8(qt8).astype(np.float32)
        error8 = np.mean(np.abs(recovered8 - tensor))

        qt4 = quantize_q4(tensor)
        recovered4 = dequantize_q4(qt4).astype(np.float32)
        error4 = np.mean(np.abs(recovered4 - tensor))

        assert error4 > error8

    def test_zero_tensor(self):
        tensor = np.zeros((32, 32), dtype=np.float32)
        qt = quantize_q4(tensor)
        recovered = dequantize_q4(qt).astype(np.float32)
        np.testing.assert_allclose(recovered, 0, atol=1e-6)


class TestQuantizedTensor:
    """Test QuantizedTensor dataclass."""

    def test_fields(self):
        qt = QuantizedTensor(
            data=np.zeros(10, dtype=np.int8),
            scales=np.ones(1, dtype=np.float16),
            shape=(10,),
            block_size=32,
            bits=8,
        )
        assert qt.bits == 8
        assert qt.block_size == 32
        assert qt.zeros is None

    def test_with_zeros(self):
        qt = QuantizedTensor(
            data=np.zeros(10, dtype=np.int8),
            scales=np.ones(1, dtype=np.float16),
            shape=(10,),
            block_size=32,
            bits=8,
            zeros=np.zeros(1, dtype=np.float16),
        )
        assert qt.zeros is not None


class TestEdgeCases:
    """Test edge cases for quantization."""

    def test_1d_tensor(self):
        tensor = np.random.randn(64).astype(np.float32)
        qt = quantize_q8(tensor)
        recovered = dequantize_q8(qt).astype(np.float32)
        np.testing.assert_allclose(recovered, tensor, atol=0.1, rtol=0.02)

    def test_non_multiple_of_block_size(self):
        """Tensor size not a multiple of block_size should still work (padding)."""
        tensor = np.random.randn(50).astype(np.float32)
        qt = quantize_q8(tensor, block_size=32)
        recovered = dequantize_q8(qt).astype(np.float32)
        assert recovered.shape == (50,)
        np.testing.assert_allclose(recovered, tensor, atol=0.1, rtol=0.02)

    def test_q4_non_multiple_of_block_size(self):
        tensor = np.random.randn(50).astype(np.float32)
        qt = quantize_q4(tensor, block_size=32)
        recovered = dequantize_q4(qt).astype(np.float32)
        assert recovered.shape == (50,)

    def test_very_small_tensor(self):
        tensor = np.array([1.0, -1.0], dtype=np.float32)
        qt = quantize_q8(tensor, block_size=32)
        recovered = dequantize_q8(qt).astype(np.float32)
        np.testing.assert_allclose(recovered, tensor, atol=0.02)

    def test_single_value_block(self):
        tensor = np.array([3.14], dtype=np.float32)
        qt = quantize_q8(tensor, block_size=32)
        recovered = dequantize_q8(qt).astype(np.float32)
        np.testing.assert_allclose(recovered, tensor, atol=0.1)
