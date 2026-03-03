"""Quantization utilities for Qwen3.5-35B-A3B.

Supports Q4 (4-bit) and Q8 (8-bit) block-wise quantization for
reducing model size. The full 35B model at fp16 is ~70GB; with Q4
the active 3B params are ~1.5GB and total model ~18GB.

Approach: block-wise quantization with per-block scale factors.
During inference, weights are dequantized to fp16 before ANE execution
(mixed precision: quantized storage + fp16 compute).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Default block size for quantization
DEFAULT_BLOCK_SIZE = 32


@dataclass
class QuantizedTensor:
    """A quantized tensor with scale factors.

    For Q4: data stores two 4-bit values per byte (packed).
    For Q8: data stores one int8 per element.
    Scale factors are stored per block.
    """

    data: np.ndarray  # Quantized data
    scales: np.ndarray  # Per-block scale factors (float16)
    shape: tuple[int, ...]  # Original tensor shape
    block_size: int
    bits: int  # 4 or 8
    zeros: np.ndarray | None = None  # Per-block zero points (for asymmetric)


def quantize_q8(
    tensor: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> QuantizedTensor:
    """Quantize a tensor to 8-bit integers with per-block scaling.

    Symmetric quantization: value = scale * int8_value
    Range: [-127, 127] (reserve -128 for special use)

    Args:
        tensor: Input tensor (float16 or float32).
        block_size: Number of elements per quantization block.

    Returns:
        QuantizedTensor with int8 data and float16 scales.
    """
    original_shape = tensor.shape
    flat = tensor.astype(np.float32).ravel()

    # Pad to multiple of block_size
    padded_len = ((len(flat) + block_size - 1) // block_size) * block_size
    padded = np.zeros(padded_len, dtype=np.float32)
    padded[: len(flat)] = flat

    # Reshape into blocks
    blocks = padded.reshape(-1, block_size)
    num_blocks = blocks.shape[0]

    # Compute per-block scale: max absolute value / 127
    abs_max = np.max(np.abs(blocks), axis=1)
    scales = abs_max / 127.0
    scales = np.where(scales == 0, 1.0, scales)  # Avoid division by zero

    # Quantize
    quantized = np.round(blocks / scales[:, np.newaxis]).astype(np.int8)
    quantized = np.clip(quantized, -127, 127).astype(np.int8)

    return QuantizedTensor(
        data=quantized.ravel()[: len(flat)].reshape(original_shape),
        scales=scales.astype(np.float16),
        shape=original_shape,
        block_size=block_size,
        bits=8,
    )


def dequantize_q8(qtensor: QuantizedTensor) -> np.ndarray:
    """Dequantize an 8-bit tensor back to float16.

    Args:
        qtensor: Quantized tensor from quantize_q8.

    Returns:
        Dequantized tensor in float16.
    """
    flat = qtensor.data.astype(np.float32).ravel()
    block_size = qtensor.block_size

    # Pad
    padded_len = len(qtensor.scales) * block_size
    padded = np.zeros(padded_len, dtype=np.float32)
    padded[: len(flat)] = flat

    # Reshape and scale
    blocks = padded.reshape(-1, block_size)
    scales = qtensor.scales.astype(np.float32)
    dequantized = blocks * scales[:, np.newaxis]

    # Unpad and reshape
    result = dequantized.ravel()[: np.prod(qtensor.shape)]
    return result.reshape(qtensor.shape).astype(np.float16)


def quantize_q4(
    tensor: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> QuantizedTensor:
    """Quantize a tensor to 4-bit integers with per-block scaling.

    Symmetric quantization: value = scale * int4_value
    Range: [-7, 7] (4 bits signed)
    Two values are packed into a single byte.

    Args:
        tensor: Input tensor (float16 or float32).
        block_size: Number of elements per quantization block.

    Returns:
        QuantizedTensor with packed 4-bit data and float16 scales.
    """
    original_shape = tensor.shape
    flat = tensor.astype(np.float32).ravel()

    # Ensure block_size is even (for byte packing)
    assert block_size % 2 == 0, "block_size must be even for Q4 packing"

    # Pad to multiple of block_size
    padded_len = ((len(flat) + block_size - 1) // block_size) * block_size
    padded = np.zeros(padded_len, dtype=np.float32)
    padded[: len(flat)] = flat

    # Reshape into blocks
    blocks = padded.reshape(-1, block_size)
    num_blocks = blocks.shape[0]

    # Compute per-block scale: max absolute value / 7
    abs_max = np.max(np.abs(blocks), axis=1)
    scales = abs_max / 7.0
    scales = np.where(scales == 0, 1.0, scales)

    # Quantize to int4 range [-7, 7]
    quantized = np.round(blocks / scales[:, np.newaxis]).astype(np.int8)
    quantized = np.clip(quantized, -7, 7)

    # Pack two int4 values per byte
    # Low nibble: even indices, High nibble: odd indices
    flat_q = quantized.ravel()
    packed_len = padded_len // 2
    packed = np.zeros(packed_len, dtype=np.uint8)

    even = (flat_q[0::2] + 8).astype(np.uint8)  # Shift to [1, 15], 0 reserved
    odd = (flat_q[1::2] + 8).astype(np.uint8)
    packed = (even & 0x0F) | ((odd & 0x0F) << 4)

    return QuantizedTensor(
        data=packed,
        scales=scales.astype(np.float16),
        shape=original_shape,
        block_size=block_size,
        bits=4,
    )


def dequantize_q4(qtensor: QuantizedTensor) -> np.ndarray:
    """Dequantize a 4-bit packed tensor back to float16.

    Args:
        qtensor: Quantized tensor from quantize_q4.

    Returns:
        Dequantized tensor in float16.
    """
    packed = qtensor.data.ravel()
    block_size = qtensor.block_size

    # Unpack: extract low and high nibbles
    even = (packed & 0x0F).astype(np.int8) - 8  # Shift back to [-7, 7]
    odd = ((packed >> 4) & 0x0F).astype(np.int8) - 8

    # Interleave
    total_len = len(packed) * 2
    unpacked = np.empty(total_len, dtype=np.float32)
    unpacked[0::2] = even.astype(np.float32)
    unpacked[1::2] = odd.astype(np.float32)

    # Reshape into blocks and apply scales
    num_blocks = len(qtensor.scales)
    padded_len = num_blocks * block_size
    blocks = unpacked[:padded_len].reshape(-1, block_size)
    scales = qtensor.scales.astype(np.float32)
    dequantized = blocks * scales[:, np.newaxis]

    # Unpad and reshape
    total_elements = int(np.prod(qtensor.shape))
    result = dequantized.ravel()[:total_elements]
    return result.reshape(qtensor.shape).astype(np.float16)


def quantize_model_weights(
    model_path: str | Path,
    output_path: str | Path,
    bits: int = 4,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, int]:
    """Quantize all weight tensors in a model directory.

    Reads safetensors files, quantizes 2D weight matrices, and saves
    the quantized model to the output path.

    Args:
        model_path: Path to directory with safetensors files.
        output_path: Path to write quantized files.
        bits: Quantization bits (4 or 8).
        block_size: Quantization block size.

    Returns:
        Dict with quantization statistics.
    """
    from safetensors import safe_open
    from safetensors.numpy import save_file

    model_path = Path(model_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    quantize_fn = quantize_q4 if bits == 4 else quantize_q8
    stats = {
        "total_tensors": 0,
        "quantized_tensors": 0,
        "original_bytes": 0,
        "quantized_bytes": 0,
    }

    weight_files = sorted(model_path.glob("*.safetensors"))

    for wf in weight_files:
        tensors: dict[str, np.ndarray] = {}

        with safe_open(str(wf), framework="numpy") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                stats["total_tensors"] += 1
                stats["original_bytes"] += tensor.nbytes

                # Only quantize 2D weight matrices (not embeddings, norms, biases)
                if (
                    tensor.ndim == 2
                    and tensor.shape[0] >= 64
                    and tensor.shape[1] >= 64
                    and "embed" not in key
                    and "norm" not in key
                ):
                    qt = quantize_fn(tensor, block_size)
                    tensors[key + ".quantized"] = qt.data
                    tensors[key + ".scales"] = qt.scales
                    tensors[key + ".shape"] = np.array(qt.shape, dtype=np.int64)
                    stats["quantized_tensors"] += 1
                    stats["quantized_bytes"] += qt.data.nbytes + qt.scales.nbytes
                else:
                    tensors[key] = tensor
                    stats["quantized_bytes"] += tensor.nbytes

        out_file = output_path / wf.name
        save_file(tensors, str(out_file))

    return stats
