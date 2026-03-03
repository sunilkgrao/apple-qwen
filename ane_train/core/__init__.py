"""Core ANE infrastructure for ane-train.

Provides low-level access to the Apple Neural Engine via reverse-engineered
private APIs from AppleNeuralEngine.framework.

Key classes:
    ANEClient: Compile and run MIL programs on the ANE.
    ANEKernel: A compiled program ready for evaluation.
    IOSurfaceBuffer: Shared memory buffers for ANE data transfer.
    MILProgram: Builder for MIL (Model Intermediate Language) programs.
    MemoryManager: Unified memory management with pooling and caching.
"""

from .ane_client import ANEClient, ANEKernel
from .iosurface import (
    IOSurfaceBuffer,
    create_iosurface,
    iosurface_to_tensor,
    tensor_to_iosurface,
)
from .memory_manager import (
    IOSurfacePool,
    KernelCache,
    MemoryInfo,
    MemoryManager,
    WeightStreamer,
    get_memory_info,
)
from .mil_compiler import (
    DType,
    MILProgram,
    MILVar,
    build_conv_program,
    build_fused_qkv_program,
    build_matmul_program,
    build_single_weight_blob,
    build_weight_blob,
)

__all__ = [
    # ANE client
    "ANEClient",
    "ANEKernel",
    # IOSurface
    "IOSurfaceBuffer",
    "create_iosurface",
    "tensor_to_iosurface",
    "iosurface_to_tensor",
    # MIL compiler
    "MILProgram",
    "MILVar",
    "DType",
    "build_conv_program",
    "build_matmul_program",
    "build_fused_qkv_program",
    "build_weight_blob",
    "build_single_weight_blob",
    # Memory management
    "MemoryManager",
    "MemoryInfo",
    "IOSurfacePool",
    "KernelCache",
    "WeightStreamer",
    "get_memory_info",
]
