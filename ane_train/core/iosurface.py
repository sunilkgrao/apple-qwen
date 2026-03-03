"""IOSurface shared memory for ANE data transfer.

Provides zero-copy IOSurface allocation, CPU mapping, and fp16 tensor I/O
in the ANE-native [1,C,1,S] channel-first layout.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Load IOSurface framework
# ---------------------------------------------------------------------------

_iosurface_path = ctypes.util.find_library("IOSurface")
if _iosurface_path is None:
    _iosurface_path = "/System/Library/Frameworks/IOSurface.framework/IOSurface"
_iosurface_lib = ctypes.cdll.LoadLibrary(_iosurface_path)

# ---------------------------------------------------------------------------
# CoreFoundation helpers (for building the property dictionary)
# ---------------------------------------------------------------------------

_cf_path = ctypes.util.find_library("CoreFoundation")
if _cf_path is None:
    _cf_path = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_cf = ctypes.cdll.LoadLibrary(_cf_path)

CFTypeRef = ctypes.c_void_p
CFIndex = ctypes.c_long
CFAllocatorRef = ctypes.c_void_p

_cf.CFDictionaryCreate.restype = CFTypeRef
_cf.CFDictionaryCreate.argtypes = [
    CFAllocatorRef,
    ctypes.POINTER(CFTypeRef),  # keys
    ctypes.POINTER(CFTypeRef),  # values
    CFIndex,
    ctypes.c_void_p,  # key callbacks
    ctypes.c_void_p,  # value callbacks
]

_cf.CFNumberCreate.restype = CFTypeRef
_cf.CFNumberCreate.argtypes = [CFAllocatorRef, ctypes.c_int, ctypes.c_void_p]

_cf.CFStringCreateWithCString.restype = CFTypeRef
_cf.CFStringCreateWithCString.argtypes = [CFAllocatorRef, ctypes.c_char_p, ctypes.c_uint32]

_cf.CFRelease.restype = None
_cf.CFRelease.argtypes = [CFTypeRef]

_cf.CFRetain.restype = CFTypeRef
_cf.CFRetain.argtypes = [CFTypeRef]

# kCFStringEncodingUTF8 = 0x08000100
_kCFStringEncodingUTF8 = 0x08000100
# kCFNumberSInt64Type = 4 (actually kCFNumberLongLongType)
_kCFNumberSInt64Type = 4

# CoreFoundation dictionary callback constants
_kCFTypeDictionaryKeyCallBacks = ctypes.c_void_p.in_dll(_cf, "kCFTypeDictionaryKeyCallBacks")
_kCFTypeDictionaryValueCallBacks = ctypes.c_void_p.in_dll(_cf, "kCFTypeDictionaryValueCallBacks")

# ---------------------------------------------------------------------------
# IOSurface C API bindings
# ---------------------------------------------------------------------------

IOSurfaceRef = ctypes.c_void_p

_iosurface_lib.IOSurfaceCreate.restype = IOSurfaceRef
_iosurface_lib.IOSurfaceCreate.argtypes = [CFTypeRef]

_iosurface_lib.IOSurfaceLock.restype = ctypes.c_int
_iosurface_lib.IOSurfaceLock.argtypes = [IOSurfaceRef, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]

_iosurface_lib.IOSurfaceUnlock.restype = ctypes.c_int
_iosurface_lib.IOSurfaceUnlock.argtypes = [IOSurfaceRef, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]

_iosurface_lib.IOSurfaceGetBaseAddress.restype = ctypes.c_void_p
_iosurface_lib.IOSurfaceGetBaseAddress.argtypes = [IOSurfaceRef]

_iosurface_lib.IOSurfaceGetAllocSize.restype = ctypes.c_size_t
_iosurface_lib.IOSurfaceGetAllocSize.argtypes = [IOSurfaceRef]

_iosurface_lib.IOSurfaceGetWidth.restype = ctypes.c_size_t
_iosurface_lib.IOSurfaceGetWidth.argtypes = [IOSurfaceRef]

_iosurface_lib.IOSurfaceIncrementUseCount.restype = None
_iosurface_lib.IOSurfaceIncrementUseCount.argtypes = [IOSurfaceRef]

_iosurface_lib.IOSurfaceDecrementUseCount.restype = None
_iosurface_lib.IOSurfaceDecrementUseCount.argtypes = [IOSurfaceRef]

_iosurface_lib.IOSurfaceGetUseCount.restype = ctypes.c_int32
_iosurface_lib.IOSurfaceGetUseCount.argtypes = [IOSurfaceRef]

# CFRelease is used to free IOSurface (it's a CF type)

# Lock flags
_kIOSurfaceLockReadOnly: int = 0x00000001

# ---------------------------------------------------------------------------
# CF helper functions
# ---------------------------------------------------------------------------


def _cf_string(s: str) -> CFTypeRef:
    """Create a CFString from a Python string."""
    return _cf.CFStringCreateWithCString(None, s.encode("utf-8"), _kCFStringEncodingUTF8)


def _cf_number(value: int) -> CFTypeRef:
    """Create a CFNumber (int64) from a Python int."""
    val = ctypes.c_longlong(value)
    return _cf.CFNumberCreate(None, _kCFNumberSInt64Type, ctypes.byref(val))


def _cf_dict(pairs: list[tuple[str, int]]) -> CFTypeRef:
    """Create a CFDictionary from string->int pairs."""
    n = len(pairs)
    keys_arr = (CFTypeRef * n)()
    vals_arr = (CFTypeRef * n)()
    cf_objects: list[CFTypeRef] = []

    for i, (k, v) in enumerate(pairs):
        ks = _cf_string(k)
        vs = _cf_number(v)
        keys_arr[i] = ks
        vals_arr[i] = vs
        cf_objects.extend([ks, vs])

    result = _cf.CFDictionaryCreate(
        None,
        keys_arr,
        vals_arr,
        n,
        ctypes.byref(_kCFTypeDictionaryKeyCallBacks),
        ctypes.byref(_kCFTypeDictionaryValueCallBacks),
    )

    for obj in cf_objects:
        _cf.CFRelease(obj)

    return result


# IOSurface property key strings (matching the Obj-C kIOSurface* constants)
_IOSURFACE_WIDTH = "IOSurfaceWidth"
_IOSURFACE_HEIGHT = "IOSurfaceHeight"
_IOSURFACE_BYTES_PER_ELEMENT = "IOSurfaceBytesPerElement"
_IOSURFACE_BYTES_PER_ROW = "IOSurfaceBytesPerRow"
_IOSURFACE_ALLOC_SIZE = "IOSurfaceAllocSize"
_IOSURFACE_PIXEL_FORMAT = "IOSurfacePixelFormat"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class IOSurfaceBuffer:
    """A wrapper around an IOSurface allocation for ANE data transfer.

    IOSurface buffers are allocated in unified memory accessible by both
    CPU and ANE without copies. Data is stored in fp16 format in the
    ANE-native [1,C,1,S] channel-first layout.
    """

    def __init__(self, size_bytes: int) -> None:
        """Allocate an IOSurface buffer of the given size in bytes.

        The size should account for fp16 storage: channels * spatial * 2.
        """
        if size_bytes <= 0:
            raise ValueError(f"size_bytes must be positive, got {size_bytes}")

        # Match the reference: flat 1D surface with Width=bytes, Height=1
        props = _cf_dict([
            (_IOSURFACE_WIDTH, size_bytes),
            (_IOSURFACE_HEIGHT, 1),
            (_IOSURFACE_BYTES_PER_ELEMENT, 1),
            (_IOSURFACE_BYTES_PER_ROW, size_bytes),
            (_IOSURFACE_ALLOC_SIZE, size_bytes),
            (_IOSURFACE_PIXEL_FORMAT, 0),
        ])

        self._ref: IOSurfaceRef = _iosurface_lib.IOSurfaceCreate(props)
        _cf.CFRelease(props)

        if not self._ref:
            raise RuntimeError(f"IOSurfaceCreate failed for {size_bytes} bytes")

        self._size_bytes = size_bytes
        self._released = False

    @property
    def ref(self) -> IOSurfaceRef:
        """Return the raw IOSurfaceRef handle for passing to ANE APIs."""
        if self._released:
            raise RuntimeError("IOSurface has been released")
        return self._ref

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def lock(self, read_only: bool = False) -> ctypes.c_void_p:
        """Lock the surface for CPU access and return the base address.

        Must be paired with unlock(). For read-only access, pass
        read_only=True (uses kIOSurfaceLockReadOnly).
        """
        if self._released:
            raise RuntimeError("IOSurface has been released")
        flags = _kIOSurfaceLockReadOnly if read_only else 0
        _iosurface_lib.IOSurfaceLock(self._ref, flags, None)
        return _iosurface_lib.IOSurfaceGetBaseAddress(self._ref)

    def unlock(self, read_only: bool = False) -> None:
        """Unlock the surface after CPU access."""
        if self._released:
            raise RuntimeError("IOSurface has been released")
        flags = _kIOSurfaceLockReadOnly if read_only else 0
        _iosurface_lib.IOSurfaceUnlock(self._ref, flags, None)

    def write(self, data: bytes | np.ndarray) -> None:
        """Write raw bytes or a numpy array into the IOSurface.

        If a numpy array is given, it's written as raw bytes. Make sure
        the dtype and layout match what ANE expects (typically fp16,
        channel-first [C,S] contiguous).
        """
        if isinstance(data, np.ndarray):
            raw = data.tobytes()
        else:
            raw = data

        if len(raw) > self._size_bytes:
            raise ValueError(
                f"Data size {len(raw)} exceeds buffer size {self._size_bytes}"
            )

        addr = self.lock(read_only=False)
        ctypes.memmove(addr, raw, len(raw))
        self.unlock(read_only=False)

    def read(self, size: Optional[int] = None) -> bytes:
        """Read raw bytes from the IOSurface.

        Returns the full buffer contents if size is None.
        """
        if size is None:
            size = self._size_bytes

        addr = self.lock(read_only=True)
        buf = ctypes.string_at(addr, size)
        self.unlock(read_only=True)
        return buf

    def write_fp16_tensor(self, tensor: np.ndarray, channels: int, spatial: int) -> None:
        """Write a float32 tensor into the IOSurface as fp16 in [C,S] layout.

        The tensor should be in [channels, spatial] shape (channel-first).
        If the tensor is float32, it will be converted to float16.
        """
        if tensor.shape != (channels, spatial):
            raise ValueError(
                f"Expected shape ({channels}, {spatial}), got {tensor.shape}"
            )

        fp16 = tensor.astype(np.float16) if tensor.dtype != np.float16 else tensor
        fp16_contiguous = np.ascontiguousarray(fp16)

        expected_bytes = channels * spatial * 2
        if expected_bytes > self._size_bytes:
            raise ValueError(
                f"Tensor requires {expected_bytes} bytes but buffer is {self._size_bytes}"
            )

        self.write(fp16_contiguous)

    def read_fp16_tensor(self, channels: int, spatial: int) -> np.ndarray:
        """Read fp16 data from the IOSurface and return as float32 [C,S] array."""
        nbytes = channels * spatial * 2
        raw = self.read(size=nbytes)
        fp16 = np.frombuffer(raw, dtype=np.float16).reshape(channels, spatial)
        return fp16.astype(np.float32)

    def write_fp32_flat(self, data: np.ndarray) -> None:
        """Write float32 data directly (no fp16 conversion).

        Used when the MIL program expects fp32 I/O (with internal casts).
        """
        fp32 = np.ascontiguousarray(data.astype(np.float32))
        raw = fp32.tobytes()
        if len(raw) > self._size_bytes:
            raise ValueError(
                f"Data requires {len(raw)} bytes but buffer is {self._size_bytes}"
            )
        self.write(raw)

    def read_fp32_flat(self, count: int) -> np.ndarray:
        """Read float32 data directly (no fp16 conversion)."""
        nbytes = count * 4
        raw = self.read(size=nbytes)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def zero(self) -> None:
        """Zero out the entire buffer."""
        addr = self.lock(read_only=False)
        ctypes.memset(addr, 0, self._size_bytes)
        self.unlock(read_only=False)

    def release(self) -> None:
        """Release the IOSurface. Idempotent."""
        if not self._released and self._ref:
            _cf.CFRelease(self._ref)
            self._ref = None
            self._released = True

    def __del__(self) -> None:
        self.release()

    def __repr__(self) -> str:
        status = "released" if self._released else "active"
        return f"IOSurfaceBuffer({self._size_bytes} bytes, {status})"


def create_iosurface(size_bytes: int) -> IOSurfaceBuffer:
    """Create an IOSurface buffer of the given size."""
    return IOSurfaceBuffer(size_bytes)


def tensor_to_iosurface(
    tensor: np.ndarray, channels: int, spatial: int
) -> IOSurfaceBuffer:
    """Create an IOSurface and fill it with a tensor in [C,S] fp16 layout."""
    buf = IOSurfaceBuffer(channels * spatial * 2)
    buf.write_fp16_tensor(tensor, channels, spatial)
    return buf


def iosurface_to_tensor(
    buf: IOSurfaceBuffer, channels: int, spatial: int
) -> np.ndarray:
    """Read an IOSurface as a float32 [C,S] tensor."""
    return buf.read_fp16_tensor(channels, spatial)
