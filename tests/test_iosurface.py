"""Tests for ane_train.core.iosurface.

Tests IOSurface buffer creation, read/write, fp16 tensor roundtrip,
and convenience functions. These tests allocate real IOSurface buffers
on macOS.
"""

import numpy as np
import pytest

from ane_train.core.iosurface import (
    IOSurfaceBuffer,
    create_iosurface,
    iosurface_to_tensor,
    tensor_to_iosurface,
)


class TestIOSurfaceBuffer:
    """Test IOSurfaceBuffer allocation and I/O."""

    def test_create(self):
        """Buffer creation should succeed for valid sizes."""
        buf = IOSurfaceBuffer(1024)
        assert buf.size_bytes == 1024
        assert buf.ref is not None
        buf.release()

    def test_create_invalid_size(self):
        """Buffer creation with non-positive size should raise."""
        with pytest.raises(ValueError, match="positive"):
            IOSurfaceBuffer(0)
        with pytest.raises(ValueError, match="positive"):
            IOSurfaceBuffer(-1)

    def test_write_read_bytes(self):
        """Write raw bytes and read them back."""
        buf = IOSurfaceBuffer(256)
        data = b"\xAB" * 100
        buf.write(data)
        result = buf.read(100)
        assert result == data
        buf.release()

    def test_write_exceeds_buffer_raises(self):
        """Writing more than buffer size should raise."""
        buf = IOSurfaceBuffer(64)
        with pytest.raises(ValueError, match="exceeds buffer size"):
            buf.write(b"\x00" * 128)
        buf.release()

    def test_write_read_numpy(self):
        """Write a numpy array and read it back as bytes."""
        buf = IOSurfaceBuffer(32)
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        buf.write(arr)
        raw = buf.read(16)  # 4 floats * 4 bytes
        recovered = np.frombuffer(raw, dtype=np.float32)
        np.testing.assert_array_equal(recovered, arr)
        buf.release()

    def test_fp16_tensor_roundtrip(self):
        """Write float32 tensor as fp16, read back as float32."""
        channels, spatial = 8, 4
        buf = IOSurfaceBuffer(channels * spatial * 2)  # fp16
        tensor = np.random.randn(channels, spatial).astype(np.float32)
        buf.write_fp16_tensor(tensor, channels, spatial)
        recovered = buf.read_fp16_tensor(channels, spatial)

        # fp16 introduces some error
        np.testing.assert_allclose(recovered, tensor, atol=0.01, rtol=0.01)
        buf.release()

    def test_fp16_tensor_shape_mismatch(self):
        """write_fp16_tensor should raise on shape mismatch."""
        buf = IOSurfaceBuffer(64)
        tensor = np.ones((3, 5), dtype=np.float32)
        with pytest.raises(ValueError, match="Expected shape"):
            buf.write_fp16_tensor(tensor, 4, 4)
        buf.release()

    def test_fp32_flat_roundtrip(self):
        """Write and read flat fp32 data."""
        buf = IOSurfaceBuffer(32)
        data = np.array([1.5, -2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        buf.write_fp32_flat(data)
        recovered = buf.read_fp32_flat(8)
        np.testing.assert_array_equal(recovered, data)
        buf.release()

    def test_zero(self):
        """zero() should fill the buffer with zeros."""
        buf = IOSurfaceBuffer(64)
        buf.write(b"\xFF" * 64)
        buf.zero()
        data = buf.read(64)
        assert data == b"\x00" * 64
        buf.release()

    def test_release_idempotent(self):
        """release() should be idempotent."""
        buf = IOSurfaceBuffer(64)
        buf.release()
        buf.release()  # Should not raise
        assert buf._released is True

    def test_access_after_release_raises(self):
        """Accessing ref/lock after release should raise."""
        buf = IOSurfaceBuffer(64)
        buf.release()
        with pytest.raises(RuntimeError, match="released"):
            _ = buf.ref
        with pytest.raises(RuntimeError, match="released"):
            buf.lock()
        with pytest.raises(RuntimeError, match="released"):
            buf.unlock()

    def test_repr(self):
        """Test __repr__ for active and released states."""
        buf = IOSurfaceBuffer(128)
        assert "128 bytes" in repr(buf)
        assert "active" in repr(buf)
        buf.release()
        assert "released" in repr(buf)

    def test_read_full_buffer(self):
        """read() with no size arg should return full buffer."""
        buf = IOSurfaceBuffer(32)
        buf.zero()
        data = buf.read()
        assert len(data) == 32
        buf.release()


class TestConvenienceFunctions:
    """Test module-level convenience functions."""

    def test_create_iosurface(self):
        """create_iosurface should return a valid buffer."""
        buf = create_iosurface(256)
        assert isinstance(buf, IOSurfaceBuffer)
        assert buf.size_bytes == 256
        buf.release()

    def test_tensor_to_iosurface(self):
        """tensor_to_iosurface should create buffer and write tensor."""
        tensor = np.random.randn(4, 8).astype(np.float32)
        buf = tensor_to_iosurface(tensor, channels=4, spatial=8)
        assert buf.size_bytes == 4 * 8 * 2  # fp16
        buf.release()

    def test_iosurface_to_tensor(self):
        """iosurface_to_tensor should read back the tensor."""
        tensor = np.random.randn(4, 8).astype(np.float32)
        buf = tensor_to_iosurface(tensor, channels=4, spatial=8)
        recovered = iosurface_to_tensor(buf, channels=4, spatial=8)
        np.testing.assert_allclose(recovered, tensor, atol=0.01, rtol=0.01)
        buf.release()
