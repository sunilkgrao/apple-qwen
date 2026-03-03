"""Tests for ane_train.core.ane_client.

Tests the ANEKernel dataclass and ANEClient interface. Since actual ANE
hardware may not be available, these tests focus on construction logic,
error handling, and the ANEKernel state machine.
"""

import pytest
import numpy as np

from ane_train.core.ane_client import ANEKernel, ANEClient


class TestANEKernel:
    """Test the ANEKernel dataclass and its methods."""

    def test_kernel_properties(self):
        """Test num_inputs, num_outputs properties."""
        # Create a mock kernel with fake buffers, pre-unloaded to avoid __del__ segfault
        kernel = ANEKernel(
            model=None,
            request=None,
            input_buffers=[None, None],
            output_buffers=[None, None, None],
            tmp_dir="/tmp/test",
            _unloaded=True,
        )
        assert kernel.num_inputs == 2
        assert kernel.num_outputs == 3

    def test_kernel_repr(self):
        """Test __repr__ for loaded and unloaded states."""
        kernel = ANEKernel(
            model=None,
            request=None,
            input_buffers=[None],
            output_buffers=[None],
            tmp_dir="/tmp/test",
            _unloaded=True,
        )
        assert "unloaded" in repr(kernel)
        assert "1 inputs" in repr(kernel)
        assert "1 outputs" in repr(kernel)

    def test_evaluate_after_unload_raises(self):
        """Evaluating a kernel after unload should raise RuntimeError."""
        kernel = ANEKernel(
            model=None,
            request=None,
            input_buffers=[],
            output_buffers=[],
            tmp_dir="/tmp/test",
            _unloaded=True,
        )
        with pytest.raises(RuntimeError, match="unloaded"):
            kernel.evaluate()

    def test_unload_idempotent(self, tmp_path):
        """Calling unload multiple times should not raise."""
        kernel = ANEKernel(
            model=None,
            request=None,
            input_buffers=[],
            output_buffers=[],
            tmp_dir=str(tmp_path / "nonexistent"),
        )
        kernel._unloaded = True
        # Should be a no-op
        kernel.unload()
        assert kernel._unloaded is True


class TestANEClient:
    """Test ANEClient construction and validation."""

    def test_client_init(self):
        """ANEClient should initialize without error."""
        client = ANEClient()
        assert client is not None

    def test_compile_requires_input_sizes(self):
        """compile() should raise ValueError if input_sizes is None."""
        client = ANEClient()
        with pytest.raises(ValueError, match="input_sizes is required"):
            client.compile(
                mil_text="dummy",
                input_sizes=None,
                output_sizes=[4],
            )

    def test_compile_requires_output_sizes(self):
        """compile() should raise ValueError if output_sizes is None."""
        client = ANEClient()
        with pytest.raises(ValueError, match="output_sizes is required"):
            client.compile(
                mil_text="dummy",
                input_sizes=[4],
                output_sizes=None,
            )
