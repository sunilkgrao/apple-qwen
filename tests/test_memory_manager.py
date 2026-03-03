"""Tests for ane_train.core.memory_manager.

Tests IOSurfacePool, KernelCache, WeightStreamer, and MemoryManager.
"""

import os
import tempfile

import numpy as np
import pytest

from ane_train.core.memory_manager import (
    IOSurfacePool,
    KernelCache,
    MemoryInfo,
    MemoryManager,
    WeightPage,
    WeightStreamer,
)


class TestMemoryInfo:
    """Test the MemoryInfo dataclass."""

    def test_properties(self):
        info = MemoryInfo(
            total_bytes=16 * 1024**3,
            free_bytes=4 * 1024**3,
            active_bytes=6 * 1024**3,
            inactive_bytes=2 * 1024**3,
            wired_bytes=3 * 1024**3,
            compressed_bytes=1 * 1024**3,
            available_bytes=8 * 1024**3,
        )
        assert info.used_bytes == 8 * 1024**3
        assert info.usage_fraction == 0.5
        assert abs(info.available_gb - 8.0) < 0.01
        assert abs(info.total_gb - 16.0) < 0.01


class TestIOSurfacePool:
    """Test IOSurface buffer pooling."""

    def test_acquire_creates_new(self):
        """First acquire should allocate a new buffer."""
        pool = IOSurfacePool(max_pool_bytes=1024**2)
        buf = pool.acquire(256)
        assert buf.size_bytes == 256
        assert pool.stats["allocations"] == 1
        assert pool.stats["reuses"] == 0
        buf.release()

    def test_release_and_reuse(self):
        """Released buffer should be reused on next acquire of same size."""
        pool = IOSurfacePool(max_pool_bytes=1024**2)
        buf1 = pool.acquire(256)
        pool.release(buf1)
        assert pool.pool_bytes == 256

        buf2 = pool.acquire(256)
        assert pool.stats["reuses"] == 1
        assert pool.pool_bytes == 0
        buf2.release()

    def test_pool_exceeds_max_releases_immediately(self):
        """Buffer released when pool is full should be freed immediately."""
        pool = IOSurfacePool(max_pool_bytes=256)
        buf1 = pool.acquire(128)
        buf2 = pool.acquire(128)
        buf3 = pool.acquire(128)

        pool.release(buf1)
        pool.release(buf2)
        assert pool.pool_bytes == 256

        # This one exceeds limit, should be freed
        pool.release(buf3)
        assert pool.pool_bytes == 256  # No increase

    def test_clear(self):
        """clear() should free all pooled buffers."""
        pool = IOSurfacePool(max_pool_bytes=1024**2)
        buf = pool.acquire(256)
        pool.release(buf)
        assert pool.pool_bytes == 256
        pool.clear()
        assert pool.pool_bytes == 0

    def test_stats(self):
        """stats should track allocations and reuses."""
        pool = IOSurfacePool(max_pool_bytes=1024**2)
        b1 = pool.acquire(64)
        b2 = pool.acquire(64)
        pool.release(b1)
        b3 = pool.acquire(64)

        stats = pool.stats
        assert stats["allocations"] == 2
        assert stats["reuses"] == 1
        pool.release(b2)
        pool.release(b3)
        pool.clear()


class TestKernelCache:
    """Test LRU cache for compiled ANE kernels."""

    def _make_mock_kernel(self):
        """Create a mock kernel-like object."""
        class MockKernel:
            def __init__(self):
                self.unloaded = False
            def unload(self):
                self.unloaded = True
        return MockKernel()

    def test_put_and_get(self):
        """Cache should store and retrieve kernels."""
        cache = KernelCache(max_kernels=10)
        k = self._make_mock_kernel()
        cache.put("test_key", k)
        assert cache.get("test_key") is k
        assert cache.size == 1

    def test_miss_returns_none(self):
        """get() for missing key should return None."""
        cache = KernelCache(max_kernels=10)
        assert cache.get("nonexistent") is None

    def test_lru_eviction(self):
        """Exceeding max_kernels should evict LRU entry."""
        cache = KernelCache(max_kernels=2)
        k1 = self._make_mock_kernel()
        k2 = self._make_mock_kernel()
        k3 = self._make_mock_kernel()

        cache.put("a", k1)
        cache.put("b", k2)
        cache.put("c", k3)

        # k1 should be evicted (LRU)
        assert k1.unloaded is True
        assert cache.get("a") is None
        assert cache.get("b") is k2
        assert cache.get("c") is k3
        assert cache.size == 2

    def test_access_moves_to_end(self):
        """Accessing a key should refresh its LRU position."""
        cache = KernelCache(max_kernels=2)
        k1 = self._make_mock_kernel()
        k2 = self._make_mock_kernel()
        k3 = self._make_mock_kernel()

        cache.put("a", k1)
        cache.put("b", k2)
        cache.get("a")  # Refresh 'a'
        cache.put("c", k3)  # Should evict 'b' (LRU)

        assert k2.unloaded is True
        assert cache.get("a") is k1
        assert cache.get("b") is None

    def test_remove(self):
        """remove() should unload and remove a specific kernel."""
        cache = KernelCache(max_kernels=10)
        k = self._make_mock_kernel()
        cache.put("x", k)
        cache.remove("x")
        assert k.unloaded is True
        assert cache.get("x") is None

    def test_clear(self):
        """clear() should unload all kernels."""
        cache = KernelCache(max_kernels=10)
        k1 = self._make_mock_kernel()
        k2 = self._make_mock_kernel()
        cache.put("a", k1)
        cache.put("b", k2)
        cache.clear()
        assert k1.unloaded is True
        assert k2.unloaded is True
        assert cache.size == 0

    def test_stats(self):
        """stats should track hits, misses, evictions."""
        cache = KernelCache(max_kernels=2)
        k1 = self._make_mock_kernel()
        cache.put("a", k1)
        cache.get("a")  # hit
        cache.get("b")  # miss

        stats = cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["cached"] == 1

    def test_replace_existing(self):
        """Replacing an existing key should unload the old kernel."""
        cache = KernelCache(max_kernels=10)
        k1 = self._make_mock_kernel()
        k2 = self._make_mock_kernel()
        cache.put("a", k1)
        cache.put("a", k2)
        assert k1.unloaded is True
        assert cache.get("a") is k2


class TestWeightStreamer:
    """Test weight streaming/paging."""

    def test_register_and_load(self, tmp_path):
        """Register a page and load it."""
        # Create a weight file
        data = b"\xAB\xCD" * 512
        path = tmp_path / "weights.bin"
        path.write_bytes(data)

        streamer = WeightStreamer(max_resident_bytes=1024**2)
        streamer.register_page("test", str(path), len(data))
        loaded = streamer.load_page("test")

        assert loaded == data
        assert streamer.resident_bytes == len(data)
        assert "test" in streamer.resident_pages

    def test_load_cached(self, tmp_path):
        """Second load should return cached data."""
        data = b"\x01" * 100
        path = tmp_path / "w.bin"
        path.write_bytes(data)

        streamer = WeightStreamer(max_resident_bytes=1024**2)
        streamer.register_page("w", str(path), len(data))
        d1 = streamer.load_page("w")
        d2 = streamer.load_page("w")
        assert d1 == d2

    def test_unknown_page_raises(self):
        """Loading an unregistered page should raise KeyError."""
        streamer = WeightStreamer()
        with pytest.raises(KeyError, match="Unknown weight page"):
            streamer.load_page("nonexistent")

    def test_lru_eviction(self, tmp_path):
        """Loading beyond max_resident_bytes should evict LRU pages."""
        for name in ["a", "b", "c"]:
            (tmp_path / f"{name}.bin").write_bytes(b"\x00" * 100)

        streamer = WeightStreamer(max_resident_bytes=250)
        streamer.register_page("a", str(tmp_path / "a.bin"), 100)
        streamer.register_page("b", str(tmp_path / "b.bin"), 100)
        streamer.register_page("c", str(tmp_path / "c.bin"), 100)

        streamer.load_page("a")
        streamer.load_page("b")
        # Total: 200 bytes, loading c (100) would exceed 250
        streamer.load_page("c")
        # 'a' should be evicted
        assert "a" not in streamer.resident_pages

    def test_unload_page(self, tmp_path):
        """unload_page should free memory."""
        data = b"\x01" * 200
        path = tmp_path / "w.bin"
        path.write_bytes(data)

        streamer = WeightStreamer()
        streamer.register_page("w", str(path), 200)
        streamer.load_page("w")
        assert streamer.resident_bytes == 200

        streamer.unload_page("w")
        assert streamer.resident_bytes == 0
        assert "w" not in streamer.resident_pages

    def test_clear(self, tmp_path):
        """clear() should unload all pages."""
        path = tmp_path / "w.bin"
        path.write_bytes(b"\x00" * 100)

        streamer = WeightStreamer()
        streamer.register_page("w", str(path), 100)
        streamer.load_page("w")
        streamer.clear()
        assert streamer.resident_bytes == 0


class TestMemoryManager:
    """Test the unified MemoryManager."""

    def test_init(self):
        """MemoryManager should initialize all sub-components."""
        mgr = MemoryManager(
            total_memory_bytes=8 * 1024**3,
            max_pool_bytes=1024**2,
            max_cached_kernels=10,
        )
        assert mgr.surface_pool is not None
        assert mgr.kernel_cache is not None
        assert mgr.weight_streamer is not None

    def test_acquire_release_surface(self):
        """acquire/release surface should work through the pool."""
        mgr = MemoryManager(
            total_memory_bytes=8 * 1024**3,
            max_pool_bytes=1024**2,
        )
        buf = mgr.acquire_surface(256)
        assert buf.size_bytes == 256
        mgr.release_surface(buf)

    def test_memory_stats(self):
        """memory_stats should return a dict with all sections."""
        mgr = MemoryManager(
            total_memory_bytes=8 * 1024**3,
            max_pool_bytes=1024**2,
        )
        stats = mgr.memory_stats()
        assert "system" in stats
        assert "surface_pool" in stats
        assert "kernel_cache" in stats
        assert "weight_streamer" in stats

    def test_shutdown(self):
        """shutdown should clean up all resources."""
        mgr = MemoryManager(
            total_memory_bytes=8 * 1024**3,
            max_pool_bytes=1024**2,
        )
        buf = mgr.acquire_surface(128)
        mgr.release_surface(buf)
        mgr.shutdown()
        assert mgr.surface_pool.pool_bytes == 0
