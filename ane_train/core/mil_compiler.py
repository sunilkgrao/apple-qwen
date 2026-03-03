"""MIL (Model Intermediate Language) program builder for ANE.

Generates MIL text programs that can be compiled and run on the Apple
Neural Engine via _ANEInMemoryModelDescriptor. Also builds the binary
weight blobs in the format ANE expects (64-byte header + chunk headers
+ fp16 data).

MIL programs use the format:
    program(1.3)
    [buildInfo = dict<string, string>(...)]
    {
        func main<ios18>(...) {
            ...
        } -> (outputs);
    }

Tensor layout is [1, C, 1, S] (batch=1, channels, height=1, spatial).
Weights are referenced via BLOBFILE(path="@model_path/weights/weight.bin", offset=...).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# MIL program header (matches coremltools 9.0 / coremlc on macOS 26)
# ---------------------------------------------------------------------------

_MIL_BUILD_INFO = (
    '[buildInfo = dict<string, string>({{'
    '"coremlc-component-MIL", "3520.4.1"}, '
    '{"coremlc-version", "3520.5.1"}, '
    '{"coremltools-component-milinternal", ""}, '
    '{"coremltools-version", "9.0"}'
    '})]'
)

_MIL_HEADER = f"program(1.3)\n{_MIL_BUILD_INFO}\n"


# ---------------------------------------------------------------------------
# Weight blob builder
# ---------------------------------------------------------------------------

# Weight blob format (from ane_mil_gen.h):
# - 64-byte global header: byte[0]=0x01, byte[4]=0x02
# - Per-chunk: 64-byte chunk header + raw fp16 data
#   - chunk[0:4] = 0xEF 0xBE 0xAD 0xDE (magic)
#   - chunk[4] = 0x01
#   - chunk[8:12] = data_size (uint32)
#   - chunk[16:20] = data_offset from file start (uint32)

_GLOBAL_HEADER_SIZE = 64
_CHUNK_HEADER_SIZE = 64
_CHUNK_MAGIC = b"\xEF\xBE\xAD\xDE"


def build_weight_blob(weights_list: list[np.ndarray]) -> tuple[bytes, list[int]]:
    """Build a weight blob containing one or more fp16 weight matrices.

    Each weight array is converted to fp16 and packed with proper headers.

    Args:
        weights_list: List of numpy arrays (any dtype, will be cast to fp16).
            Each array is flattened in row-major order.

    Returns:
        Tuple of (blob_bytes, offsets) where offsets[i] is the byte offset
        from file start where the fp16 data for weights_list[i] begins.
        These offsets are used in BLOBFILE references in MIL.
    """
    if not weights_list:
        raise ValueError("weights_list must not be empty")

    chunks: list[bytes] = []
    offsets: list[int] = []

    # Calculate layout: global_header + sum(chunk_header + data) for each weight
    current_offset = _GLOBAL_HEADER_SIZE
    for w in weights_list:
        fp16 = w.astype(np.float16).flatten()
        data_bytes = fp16.tobytes()
        data_size = len(data_bytes)

        # Data offset from file start = current_offset + chunk_header
        data_offset = current_offset + _CHUNK_HEADER_SIZE
        offsets.append(data_offset)

        # Build chunk header
        chunk_header = bytearray(_CHUNK_HEADER_SIZE)
        chunk_header[0:4] = _CHUNK_MAGIC
        chunk_header[4] = 0x01
        struct.pack_into("<I", chunk_header, 8, data_size)
        struct.pack_into("<I", chunk_header, 16, data_offset)

        chunks.append(bytes(chunk_header) + data_bytes)
        current_offset += _CHUNK_HEADER_SIZE + data_size

    # Build global header
    global_header = bytearray(_GLOBAL_HEADER_SIZE)
    global_header[0] = 0x01
    global_header[4] = 0x02

    blob = bytes(global_header) + b"".join(chunks)
    return blob, offsets


def build_single_weight_blob(weights: np.ndarray) -> tuple[bytes, int]:
    """Build a weight blob for a single weight matrix.

    Returns (blob_bytes, data_offset).
    """
    blob, offsets = build_weight_blob([weights])
    return blob, offsets[0]


# ---------------------------------------------------------------------------
# Type representations
# ---------------------------------------------------------------------------

class DType(Enum):
    FP16 = "fp16"
    FP32 = "fp32"
    INT32 = "int32"
    BOOL = "bool"


def _shape_str(shape: tuple[int, ...]) -> str:
    """Format a shape tuple as MIL shape string: [d0, d1, ...]."""
    return "[" + ", ".join(str(d) for d in shape) + "]"


def _tensor_type(dtype: DType, shape: tuple[int, ...]) -> str:
    """Format a MIL tensor type: tensor<fp16, [1, 256, 1, 64]>."""
    return f"tensor<{dtype.value}, {_shape_str(shape)}>"


# ---------------------------------------------------------------------------
# MIL program builder
# ---------------------------------------------------------------------------

@dataclass
class MILVar:
    """A named variable in a MIL program."""
    name: str
    dtype: DType
    shape: tuple[int, ...]

    @property
    def type_str(self) -> str:
        return _tensor_type(self.dtype, self.shape)

    def __str__(self) -> str:
        return self.name


@dataclass
class MILOp:
    """A single MIL operation."""
    text: str  # The full MIL text for this operation


@dataclass
class MILProgram:
    """Builder for MIL program text.

    Usage:
        prog = MILProgram()
        x = prog.input("x", DType.FP32, (1, 256, 1, 64))
        x16 = prog.cast(x, DType.FP16)
        w = prog.const_blobfile("W", DType.FP16, (512, 256, 1, 1), offset=128)
        y = prog.conv(x16, w)
        y32 = prog.cast(y, DType.FP32)
        prog.set_outputs([y32])
        mil_text = prog.build()
    """

    inputs: list[MILVar] = field(default_factory=list)
    ops: list[MILOp] = field(default_factory=list)
    outputs: list[MILVar] = field(default_factory=list)
    _var_counter: int = field(default=0, repr=False)
    _weight_path: str = field(default="@model_path/weights/weight.bin", repr=False)

    def _next_name(self, prefix: str) -> str:
        self._var_counter += 1
        return f"{prefix}_{self._var_counter}"

    def input(self, name: str, dtype: DType, shape: tuple[int, ...]) -> MILVar:
        """Declare a program input tensor."""
        var = MILVar(name=name, dtype=dtype, shape=shape)
        self.inputs.append(var)
        return var

    def set_outputs(self, outputs: list[MILVar]) -> None:
        """Set the program outputs."""
        self.outputs = outputs

    # -- Constants --

    def const_blobfile(
        self,
        name: str,
        dtype: DType,
        shape: tuple[int, ...],
        offset: int,
        weight_path: Optional[str] = None,
    ) -> MILVar:
        """Declare a constant loaded from a BLOBFILE."""
        var = MILVar(name=name, dtype=dtype, shape=shape)
        path = weight_path or self._weight_path
        self.ops.append(MILOp(
            f'        {var.type_str} {name} = const()[name = string("{name}"), '
            f'val = {var.type_str}(BLOBFILE(path = string("{path}"), '
            f'offset = uint64({offset})))];\n'
        ))
        return var

    def const_string(self, name: str, value: str) -> MILVar:
        """Declare a string constant."""
        var = MILVar(name=name, dtype=DType.FP32, shape=())  # dummy type
        self.ops.append(MILOp(
            f'        string {name} = const()[name = string("{name}"), '
            f'val = string("{value}")];\n'
        ))
        return var

    def const_int32(self, name: str, value: int) -> MILVar:
        """Declare an int32 scalar constant."""
        var = MILVar(name=name, dtype=DType.INT32, shape=())
        self.ops.append(MILOp(
            f'        int32 {name} = const()[name = string("{name}"), '
            f'val = int32({value})];\n'
        ))
        return var

    def const_bool(self, name: str, value: bool) -> MILVar:
        """Declare a bool constant."""
        var = MILVar(name=name, dtype=DType.BOOL, shape=())
        val_str = "true" if value else "false"
        self.ops.append(MILOp(
            f'        bool {name} = const()[name = string("{name}"), '
            f'val = bool({val_str})];\n'
        ))
        return var

    def const_tensor_int32(self, name: str, shape: tuple[int, ...], values: list[int]) -> MILVar:
        """Declare an int32 tensor constant with inline values."""
        var = MILVar(name=name, dtype=DType.INT32, shape=shape)
        vals_str = ", ".join(str(v) for v in values)
        self.ops.append(MILOp(
            f'        {var.type_str} {name} = const()[name = string("{name}"), '
            f'val = {var.type_str}([{vals_str}])];\n'
        ))
        return var

    def const_tensor_fp16(
        self, name: str, shape: tuple[int, ...], values: list[float]
    ) -> MILVar:
        """Declare an fp16 tensor constant with inline values."""
        var = MILVar(name=name, dtype=DType.FP16, shape=shape)
        vals_str = ", ".join(str(v) for v in values)
        self.ops.append(MILOp(
            f'        {var.type_str} {name} = const()[name = string("{name}"), '
            f'val = {var.type_str}([{vals_str}])];\n'
        ))
        return var

    # -- Type casting --

    def cast(self, x: MILVar, target_dtype: DType, name: Optional[str] = None) -> MILVar:
        """Cast a tensor to a different dtype."""
        op_name = name or self._next_name("cast")
        # Shape stays the same, dtype changes
        out = MILVar(name=op_name, dtype=target_dtype, shape=x.shape)

        # Need a const for the dtype string
        dtype_const = self._next_name("dtype")
        self.ops.append(MILOp(
            f'        string {dtype_const} = const()[name = string("{dtype_const}"), '
            f'val = string("{target_dtype.value}")];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = cast(dtype = {dtype_const}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    # -- Convolution (used for linear layers on ANE) --

    def conv(
        self,
        x: MILVar,
        weight: MILVar,
        bias: Optional[MILVar] = None,
        groups: int = 1,
        name: Optional[str] = None,
    ) -> MILVar:
        """1x1 convolution (used for linear layers on ANE).

        Input x:  [1, in_ch, 1, S]
        Weight:   [out_ch, in_ch/groups, 1, 1]
        Output:   [1, out_ch, 1, S]
        """
        op_name = name or self._next_name("conv")
        out_ch = weight.shape[0]
        spatial = x.shape[3] if len(x.shape) == 4 else x.shape[-1]
        out_shape = (1, out_ch, 1, spatial)
        out = MILVar(name=op_name, dtype=x.dtype, shape=out_shape)

        # Conv constants
        pad_type_name = self._next_name("c_pad_type")
        strides_name = self._next_name("c_strides")
        pad_name = self._next_name("c_pad")
        dilations_name = self._next_name("c_dilations")
        groups_name = self._next_name("c_groups")

        self.ops.append(MILOp(
            f'        string {pad_type_name} = const()[name = string("{pad_type_name}"), '
            f'val = string("valid")];\n'
        ))
        self.ops.append(MILOp(
            f'        tensor<int32, [2]> {strides_name} = const()[name = string("{strides_name}"), '
            f'val = tensor<int32, [2]>([1, 1])];\n'
        ))
        self.ops.append(MILOp(
            f'        tensor<int32, [4]> {pad_name} = const()[name = string("{pad_name}"), '
            f'val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
        ))
        self.ops.append(MILOp(
            f'        tensor<int32, [2]> {dilations_name} = const()[name = string("{dilations_name}"), '
            f'val = tensor<int32, [2]>([1, 1])];\n'
        ))
        self.ops.append(MILOp(
            f'        int32 {groups_name} = const()[name = string("{groups_name}"), '
            f'val = int32({groups})];\n'
        ))

        bias_arg = f", bias = {bias.name}" if bias else ""
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = conv('
            f'dilations = {dilations_name}, groups = {groups_name}, '
            f'pad = {pad_name}, pad_type = {pad_type_name}, '
            f'strides = {strides_name}, weight = {weight.name}, '
            f'x = {x.name}{bias_arg})[name = string("{op_name}")];\n'
        ))
        return out

    # -- Matmul --

    def matmul(
        self,
        x: MILVar,
        y: MILVar,
        transpose_x: bool = False,
        transpose_y: bool = False,
        name: Optional[str] = None,
    ) -> MILVar:
        """Matrix multiplication."""
        op_name = name or self._next_name("matmul")

        # Infer output shape from inputs and transpose flags
        x_shape = list(x.shape)
        y_shape = list(y.shape)
        if transpose_x:
            x_shape[-2], x_shape[-1] = x_shape[-1], x_shape[-2]
        if transpose_y:
            y_shape[-2], y_shape[-1] = y_shape[-1], y_shape[-2]

        out_shape = tuple(x_shape[:-1] + [y_shape[-1]])
        out = MILVar(name=op_name, dtype=x.dtype, shape=out_shape)

        tx_name = self._next_name("tx")
        ty_name = self._next_name("ty")
        self.ops.append(MILOp(
            f'        bool {tx_name} = const()[name = string("{tx_name}"), '
            f'val = bool({"true" if transpose_x else "false"})];\n'
        ))
        self.ops.append(MILOp(
            f'        bool {ty_name} = const()[name = string("{ty_name}"), '
            f'val = bool({"true" if transpose_y else "false"})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = matmul('
            f'transpose_x = {tx_name}, transpose_y = {ty_name}, '
            f'x = {x.name}, y = {y.name})[name = string("{op_name}")];\n'
        ))
        return out

    # -- Element-wise ops --

    def add(self, x: MILVar, y: MILVar, name: Optional[str] = None) -> MILVar:
        """Element-wise addition."""
        op_name = name or self._next_name("add")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = add(x = {x.name}, y = {y.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def mul(self, x: MILVar, y: MILVar, name: Optional[str] = None) -> MILVar:
        """Element-wise multiplication."""
        op_name = name or self._next_name("mul")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = mul(x = {x.name}, y = {y.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def sub(self, x: MILVar, y: MILVar, name: Optional[str] = None) -> MILVar:
        """Element-wise subtraction."""
        op_name = name or self._next_name("sub")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = sub(x = {x.name}, y = {y.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    # -- Activations --

    def relu(self, x: MILVar, name: Optional[str] = None) -> MILVar:
        """ReLU activation."""
        op_name = name or self._next_name("relu")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = relu(x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def gelu(self, x: MILVar, name: Optional[str] = None) -> MILVar:
        """GELU activation."""
        op_name = name or self._next_name("gelu")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = gelu(x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def silu(self, x: MILVar, name: Optional[str] = None) -> MILVar:
        """SiLU/Swish activation: x * sigmoid(x)."""
        op_name = name or self._next_name("silu")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = silu(x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def sigmoid(self, x: MILVar, name: Optional[str] = None) -> MILVar:
        """Sigmoid activation."""
        op_name = name or self._next_name("sigmoid")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = sigmoid(x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    # -- Softmax --

    def softmax(self, x: MILVar, axis: int = -1, name: Optional[str] = None) -> MILVar:
        """Softmax along the given axis."""
        op_name = name or self._next_name("softmax")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        axis_name = self._next_name("sm_axis")
        self.ops.append(MILOp(
            f'        int32 {axis_name} = const()[name = string("{axis_name}"), '
            f'val = int32({axis})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = softmax(axis = {axis_name}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    # -- Normalization --

    def layer_norm(
        self,
        x: MILVar,
        axes: list[int],
        gamma: Optional[MILVar] = None,
        beta: Optional[MILVar] = None,
        epsilon: float = 1e-5,
        name: Optional[str] = None,
    ) -> MILVar:
        """Layer normalization."""
        op_name = name or self._next_name("layer_norm")
        out = MILVar(name=op_name, dtype=x.dtype, shape=x.shape)
        axes_name = self._next_name("ln_axes")
        eps_name = self._next_name("ln_eps")
        axes_str = ", ".join(str(a) for a in axes)
        self.ops.append(MILOp(
            f'        tensor<int32, [{len(axes)}]> {axes_name} = const()[name = string("{axes_name}"), '
            f'val = tensor<int32, [{len(axes)}]>([{axes_str}])];\n'
        ))
        self.ops.append(MILOp(
            f'        fp32 {eps_name} = const()[name = string("{eps_name}"), '
            f'val = fp32({epsilon})];\n'
        ))
        gamma_arg = f", gamma = {gamma.name}" if gamma else ""
        beta_arg = f", beta = {beta.name}" if beta else ""
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = layer_norm('
            f'axes = {axes_name}, epsilon = {eps_name}, x = {x.name}'
            f'{gamma_arg}{beta_arg})[name = string("{op_name}")];\n'
        ))
        return out

    def rms_norm(
        self,
        x: MILVar,
        weight: MILVar,
        epsilon: float = 1e-5,
        name: Optional[str] = None,
    ) -> MILVar:
        """RMS normalization (implemented via reduce, rsqrt, mul).

        x: [1, C, 1, S], weight: [C] or [1, C, 1, 1]
        out = x * rsqrt(mean(x^2) + eps) * weight
        """
        op_name = name or self._next_name("rms_norm")

        # x^2
        x_sq = self.mul(x, x, name=self._next_name("rms_sq"))

        # reduce_mean over channels (axis=1)
        mean_name = self._next_name("rms_mean")
        # Mean of x^2 along channel axis
        mean_shape = list(x.shape)
        mean_shape[1] = 1
        mean_var = MILVar(name=mean_name, dtype=x.dtype, shape=tuple(mean_shape))
        axes_name = self._next_name("rms_axes")
        keep_name = self._next_name("rms_keep")
        self.ops.append(MILOp(
            f'        tensor<int32, [1]> {axes_name} = const()[name = string("{axes_name}"), '
            f'val = tensor<int32, [1]>([1])];\n'
        ))
        self.ops.append(MILOp(
            f'        bool {keep_name} = const()[name = string("{keep_name}"), '
            f'val = bool(true)];\n'
        ))
        self.ops.append(MILOp(
            f'        {mean_var.type_str} {mean_name} = reduce_mean('
            f'axes = {axes_name}, keep_dims = {keep_name}, x = {x_sq.name})'
            f'[name = string("{mean_name}")];\n'
        ))

        # + epsilon
        eps_name = self._next_name("rms_eps")
        eps_shape = tuple(mean_shape)
        eps_var = MILVar(name=eps_name, dtype=x.dtype, shape=eps_shape)
        # Use scalar add with const
        eps_const_name = self._next_name("rms_eps_val")
        self.ops.append(MILOp(
            f'        {x.dtype.value} {eps_const_name} = const()[name = string("{eps_const_name}"), '
            f'val = {x.dtype.value}({epsilon})];\n'
        ))
        mean_plus_eps = self.add(mean_var, MILVar(eps_const_name, x.dtype, eps_shape),
                                 name=self._next_name("rms_add_eps"))

        # rsqrt
        rsqrt_name = self._next_name("rms_rsqrt")
        rsqrt_var = MILVar(name=rsqrt_name, dtype=x.dtype, shape=mean_plus_eps.shape)
        self.ops.append(MILOp(
            f'        {rsqrt_var.type_str} {rsqrt_name} = rsqrt(x = {mean_plus_eps.name})'
            f'[name = string("{rsqrt_name}")];\n'
        ))

        # x * rsqrt
        normed = self.mul(x, rsqrt_var, name=self._next_name("rms_normed"))

        # * weight
        out = self.mul(normed, weight, name=op_name)
        return out

    # -- Shape operations --

    def transpose(
        self, x: MILVar, perm: list[int], name: Optional[str] = None
    ) -> MILVar:
        """Transpose/permute tensor dimensions."""
        op_name = name or self._next_name("transpose")
        new_shape = tuple(x.shape[i] for i in perm)
        out = MILVar(name=op_name, dtype=x.dtype, shape=new_shape)
        perm_name = self._next_name("perm")
        perm_str = ", ".join(str(p) for p in perm)
        self.ops.append(MILOp(
            f'        tensor<int32, [{len(perm)}]> {perm_name} = const()[name = string("{perm_name}"), '
            f'val = tensor<int32, [{len(perm)}]>([{perm_str}])];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = transpose(perm = {perm_name}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def reshape(
        self, x: MILVar, new_shape: tuple[int, ...], name: Optional[str] = None
    ) -> MILVar:
        """Reshape tensor."""
        op_name = name or self._next_name("reshape")
        out = MILVar(name=op_name, dtype=x.dtype, shape=new_shape)
        shape_name = self._next_name("shape")
        shape_str = ", ".join(str(s) for s in new_shape)
        self.ops.append(MILOp(
            f'        tensor<int32, [{len(new_shape)}]> {shape_name} = const()[name = string("{shape_name}"), '
            f'val = tensor<int32, [{len(new_shape)}]>([{shape_str}])];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = reshape(shape = {shape_name}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def concat(
        self, tensors: list[MILVar], axis: int, name: Optional[str] = None
    ) -> MILVar:
        """Concatenate tensors along an axis."""
        op_name = name or self._next_name("concat")
        out_shape = list(tensors[0].shape)
        out_shape[axis] = sum(t.shape[axis] for t in tensors)
        out = MILVar(name=op_name, dtype=tensors[0].dtype, shape=tuple(out_shape))
        axis_name = self._next_name("concat_axis")
        values_str = ", ".join(t.name for t in tensors)
        self.ops.append(MILOp(
            f'        int32 {axis_name} = const()[name = string("{axis_name}"), '
            f'val = int32({axis})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = concat(axis = {axis_name}, '
            f'values = ({values_str}), interleave = const()[name = string("{self._next_name("il")}"), '
            f'val = bool(false)])[name = string("{op_name}")];\n'
        ))
        return out

    def split(
        self,
        x: MILVar,
        num_splits: int,
        axis: int,
        name: Optional[str] = None,
    ) -> list[MILVar]:
        """Split tensor into equal parts along an axis."""
        op_name = name or self._next_name("split")
        split_size = x.shape[axis] // num_splits
        out_shape = list(x.shape)
        out_shape[axis] = split_size

        axis_name = self._next_name("split_axis")
        num_name = self._next_name("num_splits")
        self.ops.append(MILOp(
            f'        int32 {axis_name} = const()[name = string("{axis_name}"), '
            f'val = int32({axis})];\n'
        ))
        self.ops.append(MILOp(
            f'        int32 {num_name} = const()[name = string("{num_name}"), '
            f'val = int32({num_splits})];\n'
        ))

        outputs = []
        for i in range(num_splits):
            part_name = f"{op_name}_{i}"
            outputs.append(MILVar(name=part_name, dtype=x.dtype, shape=tuple(out_shape)))

        out_types = ", ".join(v.type_str for v in outputs)
        out_names = ", ".join(v.name for v in outputs)
        self.ops.append(MILOp(
            f'        {out_types} = split(axis = {axis_name}, '
            f'num_splits = {num_name}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return outputs

    def gather(
        self, x: MILVar, indices: MILVar, axis: int = 0, name: Optional[str] = None
    ) -> MILVar:
        """Gather elements along an axis."""
        op_name = name or self._next_name("gather")
        out_shape = list(x.shape)
        out_shape[axis] = indices.shape[0] if len(indices.shape) > 0 else 1
        out = MILVar(name=op_name, dtype=x.dtype, shape=tuple(out_shape))
        axis_name = self._next_name("gather_axis")
        self.ops.append(MILOp(
            f'        int32 {axis_name} = const()[name = string("{axis_name}"), '
            f'val = int32({axis})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = gather(axis = {axis_name}, '
            f'indices = {indices.name}, x = {x.name})[name = string("{op_name}")];\n'
        ))
        return out

    def scatter(
        self,
        data: MILVar,
        indices: MILVar,
        updates: MILVar,
        axis: int = 0,
        name: Optional[str] = None,
    ) -> MILVar:
        """Scatter updates into data along an axis."""
        op_name = name or self._next_name("scatter")
        out = MILVar(name=op_name, dtype=data.dtype, shape=data.shape)
        axis_name = self._next_name("scatter_axis")
        self.ops.append(MILOp(
            f'        int32 {axis_name} = const()[name = string("{axis_name}"), '
            f'val = int32({axis})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = scatter(axis = {axis_name}, '
            f'data = {data.name}, indices = {indices.name}, '
            f'updates = {updates.name})[name = string("{op_name}")];\n'
        ))
        return out

    # -- Attention --

    def scaled_dot_product_attention(
        self,
        query: MILVar,
        key: MILVar,
        value: MILVar,
        attn_mask: Optional[MILVar] = None,
        name: Optional[str] = None,
    ) -> MILVar:
        """Scaled dot-product attention (SDPA).

        Input shapes: [1, num_heads, seq_len, head_dim]
        Output shape: [1, num_heads, seq_len, head_dim]
        """
        op_name = name or self._next_name("sdpa")
        out = MILVar(name=op_name, dtype=query.dtype, shape=query.shape)
        mask_arg = f", attn_mask = {attn_mask.name}" if attn_mask else ""
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = scaled_dot_product_attention('
            f'query = {query.name}, key = {key.name}, value = {value.name}'
            f'{mask_arg})[name = string("{op_name}")];\n'
        ))
        return out

    # -- Reduce ops --

    def reduce_sum(
        self, x: MILVar, axes: list[int], keep_dims: bool = True,
        name: Optional[str] = None,
    ) -> MILVar:
        """Reduce sum along axes."""
        op_name = name or self._next_name("reduce_sum")
        out_shape = list(x.shape)
        for ax in axes:
            out_shape[ax] = 1 if keep_dims else 0
        if not keep_dims:
            out_shape = [s for s in out_shape if s != 0]
        out = MILVar(name=op_name, dtype=x.dtype, shape=tuple(out_shape))
        axes_name = self._next_name("rs_axes")
        keep_name = self._next_name("rs_keep")
        axes_str = ", ".join(str(a) for a in axes)
        self.ops.append(MILOp(
            f'        tensor<int32, [{len(axes)}]> {axes_name} = const()[name = string("{axes_name}"), '
            f'val = tensor<int32, [{len(axes)}]>([{axes_str}])];\n'
        ))
        self.ops.append(MILOp(
            f'        bool {keep_name} = const()[name = string("{keep_name}"), '
            f'val = bool({"true" if keep_dims else "false"})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = reduce_sum('
            f'axes = {axes_name}, keep_dims = {keep_name}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    def reduce_mean(
        self, x: MILVar, axes: list[int], keep_dims: bool = True,
        name: Optional[str] = None,
    ) -> MILVar:
        """Reduce mean along axes."""
        op_name = name or self._next_name("reduce_mean")
        out_shape = list(x.shape)
        for ax in axes:
            out_shape[ax] = 1 if keep_dims else 0
        if not keep_dims:
            out_shape = [s for s in out_shape if s != 0]
        out = MILVar(name=op_name, dtype=x.dtype, shape=tuple(out_shape))
        axes_name = self._next_name("rm_axes")
        keep_name = self._next_name("rm_keep")
        axes_str = ", ".join(str(a) for a in axes)
        self.ops.append(MILOp(
            f'        tensor<int32, [{len(axes)}]> {axes_name} = const()[name = string("{axes_name}"), '
            f'val = tensor<int32, [{len(axes)}]>([{axes_str}])];\n'
        ))
        self.ops.append(MILOp(
            f'        bool {keep_name} = const()[name = string("{keep_name}"), '
            f'val = bool({"true" if keep_dims else "false"})];\n'
        ))
        self.ops.append(MILOp(
            f'        {out.type_str} {op_name} = reduce_mean('
            f'axes = {axes_name}, keep_dims = {keep_name}, x = {x.name})'
            f'[name = string("{op_name}")];\n'
        ))
        return out

    # -- Build --

    def build(self) -> str:
        """Generate the complete MIL program text."""
        if not self.outputs:
            raise ValueError("No outputs set. Call set_outputs() first.")

        lines: list[str] = [_MIL_HEADER, "{\n"]

        # Function signature
        input_decls = ", ".join(
            f"{inp.type_str} {inp.name}" for inp in self.inputs
        )
        lines.append(f"    func main<ios18>({input_decls}) {{\n")

        # Operations
        for op in self.ops:
            lines.append(op.text)

        # Return
        output_names = ", ".join(o.name for o in self.outputs)
        lines.append(f"    }} -> ({output_names});\n")
        lines.append("}\n")

        return "".join(lines)


# ---------------------------------------------------------------------------
# Convenience functions for common patterns
# ---------------------------------------------------------------------------


def build_conv_program(
    in_ch: int, out_ch: int, spatial: int, weight_offset: int = 128
) -> str:
    """Build a MIL program for a single conv (linear layer).

    Input:  fp32 [1, in_ch, 1, spatial]
    Weight: fp16 [out_ch, in_ch, 1, 1] at weight_offset in BLOBFILE
    Output: fp32 [1, out_ch, 1, spatial]

    Internally casts fp32->fp16, does conv, casts fp16->fp32.
    """
    prog = MILProgram()
    x = prog.input("x", DType.FP32, (1, in_ch, 1, spatial))
    x16 = prog.cast(x, DType.FP16, name="cast_in")
    w = prog.const_blobfile("W", DType.FP16, (out_ch, in_ch, 1, 1), offset=weight_offset)
    y16 = prog.conv(x16, w, name="conv")
    y = prog.cast(y16, DType.FP32, name="cast_out")
    prog.set_outputs([y])
    return prog.build()


def build_matmul_program(
    in_ch: int, out_ch: int, spatial: int
) -> str:
    """Build a MIL program for a matmul with both operands as inputs.

    Input x: fp32 [1, in_ch, spatial]
    Input W: fp32 [1, out_ch, in_ch]
    Output:  fp32 [1, out_ch, spatial]
    """
    prog = MILProgram()
    x = prog.input("x", DType.FP32, (1, in_ch, spatial))
    w = prog.input("W", DType.FP32, (1, out_ch, in_ch))
    x16 = prog.cast(x, DType.FP16, name="cast_x")
    w16 = prog.cast(w, DType.FP16, name="cast_W")
    y16 = prog.matmul(w16, x16, name="mm")
    y = prog.cast(y16, DType.FP32, name="cast_out")
    prog.set_outputs([y])
    return prog.build()


def build_fused_qkv_program(
    dim: int, spatial: int, wq_offset: int, wk_offset: int, wv_offset: int
) -> str:
    """Build a MIL program for fused QKV projections (3 parallel convs).

    Input:  fp32 [1, dim, 1, spatial]
    Outputs: Q, K, V each fp32 [1, dim, 1, spatial]
    """
    prog = MILProgram()
    x = prog.input("x", DType.FP32, (1, dim, 1, spatial))
    x16 = prog.cast(x, DType.FP16, name="cast_in")

    wq = prog.const_blobfile("Wq", DType.FP16, (dim, dim, 1, 1), offset=wq_offset)
    wk = prog.const_blobfile("Wk", DType.FP16, (dim, dim, 1, 1), offset=wk_offset)
    wv = prog.const_blobfile("Wv", DType.FP16, (dim, dim, 1, 1), offset=wv_offset)

    q16 = prog.conv(x16, wq, name="conv_q")
    k16 = prog.conv(x16, wk, name="conv_k")
    v16 = prog.conv(x16, wv, name="conv_v")

    q = prog.cast(q16, DType.FP32, name="cast_q")
    k = prog.cast(k16, DType.FP32, name="cast_k")
    v = prog.cast(v16, DType.FP32, name="cast_v")

    prog.set_outputs([q, k, v])
    return prog.build()
