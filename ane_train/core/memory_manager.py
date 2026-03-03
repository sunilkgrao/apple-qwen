"""Memory pool manager for ANE operations.

Manages IOSurface allocations, provides an LRU cache for compiled ANE
programs, handles weight streaming/paging for large models, and monitors
memory pressure on macOS.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .iosurface import IOSurfaceBuffer

if TYPE_CHECKING:
    from .ane_client import ANEKernel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# macOS memory pressure monitoring (via vm_stat command + sysctl)
# ---------------------------------------------------------------------------

_libc_path = ctypes.util.find_library("c")
if _libc_path is None:
    _libc_path = "/usr/lib/libSystem.B.dylib"
_libc = ctypes.cdll.LoadLibrary(_libc_path)


def _get_total_memory() -> int:
    """Get total physical memory via sysctl HW_MEMSIZE."""
    _libc.sysctl.restype = ctypes.c_int
    _libc.sysctl.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_uint,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    # CTL_HW=6, HW_MEMSIZE=24
    mib = (ctypes.c_int * 2)(6, 24)
    mem_size = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(mem_size))
    _libc.sysctl(mib, 2, ctypes.byref(mem_size), ctypes.byref(size), None, 0)
    return mem_size.value


def _parse_vm_stat() -> dict[str, int]:
    """Parse output of vm_stat command to get page counts."""
    import subprocess
    result = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5)
    if result.returncode != 0:
        return {}

    stats: dict[str, int] = {}
    page_size = 16384  # default
    for line in result.stdout.splitlines():
        if "page size of" in line:
            # "Mach Virtual Memory Statistics: (page size of 16384 bytes)"
            parts = line.split("page size of")
            if len(parts) == 2:
                page_size = int(parts[1].strip().split()[0])
            stats["_page_size"] = page_size
            continue
        if ":" in line:
            key, _, val = line.partition(":")
            key = key.strip().strip('"').lower().replace(" ", "_")
            val = val.strip().rstrip(".")
            try:
                stats[key] = int(val)
            except ValueError:
                pass
    return stats


@dataclass
class MemoryInfo:
    """Current memory usage information."""
    total_bytes: int
    free_bytes: int
    active_bytes: int
    inactive_bytes: int
    wired_bytes: int
    compressed_bytes: int
    available_bytes: int  # free + inactive + purgeable

    @property
    def used_bytes(self) -> int:
        return self.total_bytes - self.available_bytes

    @property
    def usage_fraction(self) -> float:
        return self.used_bytes / self.total_bytes if self.total_bytes > 0 else 0.0

    @property
    def available_gb(self) -> float:
        return self.available_bytes / (1024 ** 3)

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024 ** 3)


def get_memory_info() -> MemoryInfo:
    """Query current system memory usage."""
    total = _get_total_memory()

    try:
        stats = _parse_vm_stat()
    except Exception:
        return MemoryInfo(
            total_bytes=total,
            free_bytes=0,
            active_bytes=0,
            inactive_bytes=0,
            wired_bytes=0,
            compressed_bytes=0,
            available_bytes=total // 2,
        )

    page_size = stats.get("_page_size", 16384)
    free = stats.get("pages_free", 0) * page_size
    active = stats.get("pages_active", 0) * page_size
    inactive = stats.get("pages_inactive", 0) * page_size
    wired = stats.get("pages_wired_down", 0) * page_size
    compressed = stats.get("pages_occupied_by_compressor", 0) * page_size
    purgeable = stats.get("pages_purgeable", 0) * page_size

    available = free + inactive + purgeable

    return MemoryInfo(
        total_bytes=total,
        free_bytes=free,
        active_bytes=active,
        inactive_bytes=inactive,
        wired_bytes=wired,
        compressed_bytes=compressed,
        available_bytes=available,
    )


# ---------------------------------------------------------------------------
# IOSurface pool
# ---------------------------------------------------------------------------


class IOSurfacePool:
    """Pool of reusable IOSurface buffers to reduce allocation overhead.

    Buffers are bucketed by size. When a buffer is released back to the
    pool, it can be reused by a subsequent allocation of the same size.
    """

    def __init__(self, max_pool_bytes: int = 4 * 1024 ** 3) -> None:
        """Create a buffer pool.

        Args:
            max_pool_bytes: Maximum total bytes to keep in the pool.
                Buffers beyond this limit are released immediately.
        """
        self._pool: dict[int, list[IOSurfaceBuffer]] = {}
        self._pool_bytes: int = 0
        self._max_pool_bytes = max_pool_bytes
        self._lock = threading.Lock()
        self._stats_alloc = 0
        self._stats_reuse = 0

    def acquire(self, size_bytes: int) -> IOSurfaceBuffer:
        """Get a buffer of the given size (from pool or newly allocated)."""
        with self._lock:
            if size_bytes in self._pool and self._pool[size_bytes]:
                buf = self._pool[size_bytes].pop()
                self._pool_bytes -= size_bytes
                self._stats_reuse += 1
                buf.zero()
                return buf

        self._stats_alloc += 1
        return IOSurfaceBuffer(size_bytes)

    def release(self, buf: IOSurfaceBuffer) -> None:
        """Return a buffer to the pool for reuse."""
        with self._lock:
            if self._pool_bytes + buf.size_bytes > self._max_pool_bytes:
                buf.release()
                return

            size = buf.size_bytes
            if size not in self._pool:
                self._pool[size] = []
            self._pool[size].append(buf)
            self._pool_bytes += size

    def clear(self) -> None:
        """Release all pooled buffers."""
        with self._lock:
            for bufs in self._pool.values():
                for buf in bufs:
                    buf.release()
            self._pool.clear()
            self._pool_bytes = 0

    @property
    def pool_bytes(self) -> int:
        return self._pool_bytes

    @property
    def stats(self) -> dict[str, int]:
        return {
            "allocations": self._stats_alloc,
            "reuses": self._stats_reuse,
            "pool_bytes": self._pool_bytes,
            "pool_buffers": sum(len(v) for v in self._pool.values()),
        }


# ---------------------------------------------------------------------------
# LRU cache for compiled ANE kernels
# ---------------------------------------------------------------------------


class KernelCache:
    """LRU cache for compiled ANE kernels.

    Kernels are keyed by a string identifier (typically a hash of the
    MIL text + weight content). When the cache exceeds its limit, the
    least recently used kernel is unloaded.

    The ~119 compile limit per process means we need to be strategic
    about what we keep loaded.
    """

    def __init__(self, max_kernels: int = 80) -> None:
        """Create a kernel cache.

        Args:
            max_kernels: Maximum number of kernels to keep loaded.
                Default 80, conservative vs the ~119 process limit.
        """
        self._cache: OrderedDict[str, ANEKernel] = OrderedDict()
        self._max_kernels = max_kernels
        self._lock = threading.Lock()
        self._stats_hits = 0
        self._stats_misses = 0
        self._stats_evictions = 0

    def get(self, key: str) -> Optional["ANEKernel"]:
        """Look up a kernel by key. Returns None if not cached."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._stats_hits += 1
                return self._cache[key]
            self._stats_misses += 1
            return None

    def put(self, key: str, kernel: "ANEKernel") -> None:
        """Cache a compiled kernel."""
        with self._lock:
            if key in self._cache:
                # Replace existing
                old = self._cache.pop(key)
                old.unload()
            self._cache[key] = kernel
            self._cache.move_to_end(key)
            self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        """Evict LRU entries if over capacity. Must hold lock."""
        while len(self._cache) > self._max_kernels:
            _, kernel = self._cache.popitem(last=False)
            kernel.unload()
            self._stats_evictions += 1
            logger.debug("Evicted kernel from cache (count=%d)", len(self._cache))

    def remove(self, key: str) -> None:
        """Remove and unload a specific kernel."""
        with self._lock:
            if key in self._cache:
                kernel = self._cache.pop(key)
                kernel.unload()

    def clear(self) -> None:
        """Unload and remove all cached kernels."""
        with self._lock:
            for kernel in self._cache.values():
                kernel.unload()
            self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def stats(self) -> dict[str, int]:
        return {
            "hits": self._stats_hits,
            "misses": self._stats_misses,
            "evictions": self._stats_evictions,
            "cached": len(self._cache),
            "max_kernels": self._max_kernels,
        }


# ---------------------------------------------------------------------------
# Weight streamer for large models
# ---------------------------------------------------------------------------


@dataclass
class WeightPage:
    """A page of weights that can be loaded/unloaded from memory."""
    name: str
    path: str  # File path to the weight data
    size_bytes: int
    data: Optional[bytes] = field(default=None, repr=False)
    loaded: bool = False
    last_used: float = 0.0


class WeightStreamer:
    """Manages weight streaming/paging for models too large to fit entirely in memory.

    For Qwen3.5-35B-A3B with 35B total parameters but only ~3B active
    (MoE architecture), we need to efficiently page expert weights in/out
    of the ANE compile cache.

    Strategy:
    - Keep shared weights (embeddings, attention, router) always resident
    - Page expert weights on demand using mmap for fast loading
    - Track which experts are hot and keep them loaded
    """

    def __init__(
        self,
        max_resident_bytes: int = 64 * 1024 ** 3,
        weight_dir: Optional[str] = None,
    ) -> None:
        """Create a weight streamer.

        Args:
            max_resident_bytes: Maximum bytes of weights to keep in memory.
                Defaults to 64GB (half of 128GB on M3 Max).
            weight_dir: Directory containing weight files.
        """
        self._pages: dict[str, WeightPage] = {}
        self._resident_bytes: int = 0
        self._max_resident_bytes = max_resident_bytes
        self._weight_dir = weight_dir
        self._lock = threading.Lock()
        self._access_order: list[str] = []  # LRU tracking

    def register_page(self, name: str, path: str, size_bytes: int) -> None:
        """Register a weight page without loading it."""
        self._pages[name] = WeightPage(
            name=name, path=path, size_bytes=size_bytes,
        )

    def load_page(self, name: str) -> bytes:
        """Load a weight page into memory. Returns the raw bytes.

        If the page is already loaded, returns the cached data.
        Evicts LRU pages if memory limit is reached.
        """
        with self._lock:
            page = self._pages.get(name)
            if page is None:
                raise KeyError(f"Unknown weight page: {name}")

            if page.loaded and page.data is not None:
                page.last_used = time.monotonic()
                self._touch_lru(name)
                return page.data

            # Check if we need to evict
            while (
                self._resident_bytes + page.size_bytes > self._max_resident_bytes
                and self._access_order
            ):
                self._evict_lru()

            # Load from disk (use mmap for efficiency)
            path = page.path
            if self._weight_dir and not os.path.isabs(path):
                path = os.path.join(self._weight_dir, path)

            with open(path, "rb") as f:
                page.data = f.read()

            page.loaded = True
            page.last_used = time.monotonic()
            self._resident_bytes += page.size_bytes
            self._touch_lru(name)

            logger.debug(
                "Loaded weight page %s (%.1f MB, total resident: %.1f GB)",
                name,
                page.size_bytes / (1024 ** 2),
                self._resident_bytes / (1024 ** 3),
            )
            return page.data

    def unload_page(self, name: str) -> None:
        """Unload a weight page from memory."""
        with self._lock:
            page = self._pages.get(name)
            if page and page.loaded:
                page.data = None
                page.loaded = False
                self._resident_bytes -= page.size_bytes
                if name in self._access_order:
                    self._access_order.remove(name)

    def _touch_lru(self, name: str) -> None:
        """Move a page to the end of the LRU list. Must hold lock."""
        if name in self._access_order:
            self._access_order.remove(name)
        self._access_order.append(name)

    def _evict_lru(self) -> None:
        """Evict the least recently used page. Must hold lock."""
        if not self._access_order:
            return
        name = self._access_order.pop(0)
        page = self._pages.get(name)
        if page and page.loaded:
            page.data = None
            page.loaded = False
            self._resident_bytes -= page.size_bytes
            logger.debug("Evicted weight page %s", name)

    @property
    def resident_bytes(self) -> int:
        return self._resident_bytes

    @property
    def resident_pages(self) -> list[str]:
        return [name for name, p in self._pages.items() if p.loaded]

    def clear(self) -> None:
        """Unload all pages."""
        with self._lock:
            for page in self._pages.values():
                page.data = None
                page.loaded = False
            self._resident_bytes = 0
            self._access_order.clear()


# ---------------------------------------------------------------------------
# Unified memory manager
# ---------------------------------------------------------------------------


class MemoryManager:
    """Unified memory manager for ANE training.

    Combines IOSurface pooling, kernel caching, weight streaming,
    and memory pressure monitoring into a single interface.
    """

    def __init__(
        self,
        total_memory_bytes: int = 128 * 1024 ** 3,
        max_pool_bytes: int = 4 * 1024 ** 3,
        max_cached_kernels: int = 80,
        max_weight_resident_bytes: Optional[int] = None,
        weight_dir: Optional[str] = None,
        pressure_threshold: float = 0.85,
    ) -> None:
        """Create a unified memory manager.

        Args:
            total_memory_bytes: Total system memory (default 128GB for M3 Max).
            max_pool_bytes: Maximum IOSurface pool size.
            max_cached_kernels: Maximum compiled kernels to cache.
            max_weight_resident_bytes: Maximum weight bytes in memory.
                Defaults to half of total_memory_bytes.
            weight_dir: Directory for weight files.
            pressure_threshold: Memory usage fraction that triggers cleanup.
        """
        if max_weight_resident_bytes is None:
            max_weight_resident_bytes = total_memory_bytes // 2

        self.total_memory_bytes = total_memory_bytes
        self.pressure_threshold = pressure_threshold

        self.surface_pool = IOSurfacePool(max_pool_bytes=max_pool_bytes)
        self.kernel_cache = KernelCache(max_kernels=max_cached_kernels)
        self.weight_streamer = WeightStreamer(
            max_resident_bytes=max_weight_resident_bytes,
            weight_dir=weight_dir,
        )

    def acquire_surface(self, size_bytes: int) -> IOSurfaceBuffer:
        """Get an IOSurface buffer from the pool."""
        self._check_pressure()
        return self.surface_pool.acquire(size_bytes)

    def release_surface(self, buf: IOSurfaceBuffer) -> None:
        """Return an IOSurface buffer to the pool."""
        self.surface_pool.release(buf)

    def get_kernel(self, key: str) -> Optional["ANEKernel"]:
        """Look up a cached kernel."""
        return self.kernel_cache.get(key)

    def cache_kernel(self, key: str, kernel: "ANEKernel") -> None:
        """Cache a compiled kernel."""
        self.kernel_cache.put(key, kernel)

    def load_weights(self, page_name: str) -> bytes:
        """Load a weight page."""
        self._check_pressure()
        return self.weight_streamer.load_page(page_name)

    def _check_pressure(self) -> None:
        """Check memory pressure and trigger cleanup if needed."""
        try:
            info = get_memory_info()
            if info.usage_fraction > self.pressure_threshold:
                logger.warning(
                    "Memory pressure high (%.1f%% used, %.1f GB available). "
                    "Triggering cleanup.",
                    info.usage_fraction * 100,
                    info.available_gb,
                )
                self._cleanup()
        except Exception:
            pass  # Don't fail operations due to monitoring errors

    def _cleanup(self) -> None:
        """Release resources to reduce memory pressure."""
        # First, clear the surface pool (easiest to reclaim)
        self.surface_pool.clear()

        # If still under pressure, the kernel cache and weight streamer
        # would need more aggressive eviction, but that requires
        # re-compilation costs. Log a warning instead.
        try:
            info = get_memory_info()
            if info.usage_fraction > self.pressure_threshold:
                logger.warning(
                    "Memory still high after surface pool clear (%.1f%%). "
                    "Consider reducing max_cached_kernels or weight budget.",
                    info.usage_fraction * 100,
                )
        except Exception:
            pass

    def memory_stats(self) -> dict:
        """Get combined memory statistics."""
        try:
            system_info = get_memory_info()
            system_stats = {
                "total_gb": system_info.total_gb,
                "available_gb": system_info.available_gb,
                "usage_pct": system_info.usage_fraction * 100,
            }
        except Exception:
            system_stats = {"error": "Could not query system memory"}

        return {
            "system": system_stats,
            "surface_pool": self.surface_pool.stats,
            "kernel_cache": self.kernel_cache.stats,
            "weight_streamer": {
                "resident_bytes": self.weight_streamer.resident_bytes,
                "resident_gb": self.weight_streamer.resident_bytes / (1024 ** 3),
                "resident_pages": self.weight_streamer.resident_pages,
            },
        }

    def shutdown(self) -> None:
        """Clean up all managed resources."""
        self.surface_pool.clear()
        self.kernel_cache.clear()
        self.weight_streamer.clear()
        logger.info("MemoryManager shutdown complete")
