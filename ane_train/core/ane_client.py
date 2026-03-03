"""Python wrapper around Apple Neural Engine private APIs.

Accesses _ANEInMemoryModelDescriptor, _ANEInMemoryModel, _ANERequest,
and _ANEIOSurfaceObject from the AppleNeuralEngine.framework via the
Objective-C runtime (ctypes + objc_msgSend).

Lifecycle:
    1. Create descriptor from MIL text + weight blob
    2. Create in-memory model from descriptor
    3. Write MIL + weights to temp dir (keyed by model's hex identifier)
    4. Compile (compileWithQoS:options:error:)
    5. Load (loadWithQoS:options:error:)
    6. Evaluate (evaluateWithQoS:options:request:error:) with IOSurface I/O
    7. Unload (unloadWithQoS:error:)
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .iosurface import IOSurfaceBuffer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load frameworks
# ---------------------------------------------------------------------------

# Load the Objective-C runtime
_libobjc_path = ctypes.util.find_library("objc")
if _libobjc_path is None:
    _libobjc_path = "/usr/lib/libobjc.dylib"
_objc = ctypes.cdll.LoadLibrary(_libobjc_path)

# Load Foundation (needed for NSString, NSData, etc.)
_foundation_path = "/System/Library/Frameworks/Foundation.framework/Foundation"
ctypes.cdll.LoadLibrary(_foundation_path)

# Load the private ANE framework
_ANE_FRAMEWORK_PATH = (
    "/System/Library/PrivateFrameworks/"
    "AppleNeuralEngine.framework/AppleNeuralEngine"
)

_ane_handle = ctypes.cdll.LoadLibrary(_ANE_FRAMEWORK_PATH)

# ---------------------------------------------------------------------------
# Objective-C runtime bindings
# ---------------------------------------------------------------------------

# Type aliases
ObjCID = ctypes.c_void_p
ObjCSEL = ctypes.c_void_p
ObjCClass = ctypes.c_void_p

# objc_getClass
_objc.objc_getClass.restype = ObjCClass
_objc.objc_getClass.argtypes = [ctypes.c_char_p]

# sel_registerName
_objc.sel_registerName.restype = ObjCSEL
_objc.sel_registerName.argtypes = [ctypes.c_char_p]

# objc_msgSend - we'll create typed function pointers for each call pattern
# Use dlsym to get the actual function address (c_void_p.in_dll reads the
# function's machine code as a pointer value, giving a garbage address).
_libdl = ctypes.cdll.LoadLibrary(None)
_libdl.dlsym.restype = ctypes.c_void_p
_libdl.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_objc_msgSend_addr = _libdl.dlsym(_objc._handle, b"objc_msgSend")


def _sel(name: str) -> ObjCSEL:
    """Get a selector by name."""
    return _objc.sel_registerName(name.encode("utf-8"))


def _cls(name: str) -> ObjCClass:
    """Get a class by name."""
    c = _objc.objc_getClass(name.encode("utf-8"))
    if not c:
        raise RuntimeError(f"Objective-C class '{name}' not found")
    return c


# Pre-define typed objc_msgSend variants for different signatures
# (id, SEL, ...) -> id
def _msg_send(ret_type, arg_types):
    """Create a typed objc_msgSend function pointer."""
    func_type = ctypes.CFUNCTYPE(ret_type, ObjCID, ObjCSEL, *arg_types)
    return func_type(_objc_msgSend_addr)


# Common message send signatures
_msg_id = _msg_send(ObjCID, [])  # (id,SEL) -> id
_msg_id_id = _msg_send(ObjCID, [ObjCID])  # (id,SEL,id) -> id
_msg_id_3id = _msg_send(ObjCID, [ObjCID, ObjCID, ObjCID])  # (id,SEL,id,id,id) -> id
_msg_id_7id = _msg_send(ObjCID, [ObjCID, ObjCID, ObjCID, ObjCID, ObjCID, ObjCID, ObjCID])
_msg_bool_uint_id_err = _msg_send(
    ctypes.c_bool, [ctypes.c_uint, ObjCID, ctypes.POINTER(ObjCID)]
)
_msg_bool_uint_id_id_err = _msg_send(
    ctypes.c_bool, [ctypes.c_uint, ObjCID, ObjCID, ctypes.POINTER(ObjCID)]
)
_msg_bool_uint_err = _msg_send(
    ctypes.c_bool, [ctypes.c_uint, ctypes.POINTER(ObjCID)]
)
_msg_ulong = _msg_send(ctypes.c_ulong, [])  # (id,SEL) -> NSUInteger
_msg_id_iosurface = _msg_send(ObjCID, [ctypes.c_void_p])  # IOSurfaceRef arg

# ---------------------------------------------------------------------------
# Foundation helpers
# ---------------------------------------------------------------------------

_NSString = _cls("NSString")
_NSData = _cls("NSData")
_NSDictionary = _cls("NSDictionary")
_NSMutableDictionary = _cls("NSMutableDictionary")
_NSMutableArray = _cls("NSMutableArray")
_NSNumber = _cls("NSNumber")
_NSFileManager = _cls("NSFileManager")

# Selectors
_sel_stringWithUTF8String = _sel("stringWithUTF8String:")
_sel_UTF8String = _sel("UTF8String")
_sel_dataWithBytes_length = _sel("dataWithBytes:length:")
_sel_dataUsingEncoding = _sel("dataUsingEncoding:")
_sel_writeToFile_atomically = _sel("writeToFile:atomically:")
_sel_length = _sel("length")
_sel_alloc = _sel("alloc")
_sel_init = _sel("init")
_sel_dictionary = _sel("dictionary")
_sel_setObject_forKey = _sel("setObject:forKey:")
_sel_arrayWithCapacity = _sel("arrayWithCapacity:")
_sel_addObject = _sel("addObject:")
_sel_numberWithInt = _sel("numberWithInt:")
_sel_defaultManager = _sel("defaultManager")
_sel_createDirectoryAtPath = _sel("createDirectoryAtPath:withIntermediateDirectories:attributes:error:")
_sel_removeItemAtPath = _sel("removeItemAtPath:error:")

# NSStringEncoding NSUTF8StringEncoding = 4
_NSUTF8StringEncoding = 4


def _nsstring(s: str) -> ObjCID:
    """Create an NSString from a Python string."""
    func = ctypes.CFUNCTYPE(ObjCID, ObjCID, ObjCSEL, ctypes.c_char_p)(_objc_msgSend_addr)
    return func(_NSString, _sel_stringWithUTF8String, s.encode("utf-8"))


def _nsdata(data: bytes) -> ObjCID:
    """Create an NSData from Python bytes."""
    func = ctypes.CFUNCTYPE(ObjCID, ObjCID, ObjCSEL, ctypes.c_char_p, ctypes.c_ulong)(
        _objc_msgSend_addr
    )
    return func(_NSData, _sel_dataWithBytes_length, data, len(data))


def _nsnumber_int(value: int) -> ObjCID:
    """Create an NSNumber from an int."""
    func = ctypes.CFUNCTYPE(ObjCID, ObjCID, ObjCSEL, ctypes.c_int)(_objc_msgSend_addr)
    return func(_NSNumber, _sel_numberWithInt, value)


def _nsdict_empty() -> ObjCID:
    """Create an empty NSDictionary (@{})."""
    return _msg_id(_NSDictionary, _sel_dictionary)


def _nsmutabledict() -> ObjCID:
    """Create an empty NSMutableDictionary."""
    d = _msg_id(_NSMutableDictionary, _sel_alloc)
    return _msg_id(d, _sel_init)


def _nsdict_set(d: ObjCID, key: ObjCID, value: ObjCID) -> None:
    """Set a key-value pair in an NSMutableDictionary."""
    func = ctypes.CFUNCTYPE(None, ObjCID, ObjCSEL, ObjCID, ObjCID)(_objc_msgSend_addr)
    func(d, _sel_setObject_forKey, value, key)


def _nsmutablearray(capacity: int = 0) -> ObjCID:
    """Create an NSMutableArray."""
    func = ctypes.CFUNCTYPE(ObjCID, ObjCID, ObjCSEL, ctypes.c_ulong)(_objc_msgSend_addr)
    return func(_NSMutableArray, _sel_arrayWithCapacity, capacity)


def _nsarray_add(arr: ObjCID, obj: ObjCID) -> None:
    """Add an object to an NSMutableArray."""
    _msg_id_id(arr, _sel_addObject, obj)


def _nsstring_to_str(ns: ObjCID) -> str:
    """Convert an NSString to a Python string."""
    func = ctypes.CFUNCTYPE(ctypes.c_char_p, ObjCID, ObjCSEL)(_objc_msgSend_addr)
    raw = func(ns, _sel_UTF8String)
    return raw.decode("utf-8") if raw else ""


def _nsdata_writeToFile(data: ObjCID, path: str) -> None:
    """Write NSData to a file."""
    func = ctypes.CFUNCTYPE(ctypes.c_bool, ObjCID, ObjCSEL, ObjCID, ctypes.c_bool)(
        _objc_msgSend_addr
    )
    func(data, _sel_writeToFile_atomically, _nsstring(path), True)


def _nsfilemanager_default() -> ObjCID:
    """Get [NSFileManager defaultManager]."""
    return _msg_id(_NSFileManager, _sel_defaultManager)


def _mkdir_p(path: str) -> None:
    """Create directory with intermediate directories (like mkdir -p)."""
    os.makedirs(path, exist_ok=True)


def _rmtree(path: str) -> None:
    """Remove a directory tree."""
    import shutil
    shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------------------
# ANE class references
# ---------------------------------------------------------------------------

_ANEInMemoryModelDescriptor = _cls("_ANEInMemoryModelDescriptor")
_ANEInMemoryModel = _cls("_ANEInMemoryModel")
_ANERequest = _cls("_ANERequest")
_ANEIOSurfaceObject = _cls("_ANEIOSurfaceObject")

# ANE selectors
_sel_modelWithMILText_weights_optionsPlist = _sel("modelWithMILText:weights:optionsPlist:")
_sel_inMemoryModelWithDescriptor = _sel("inMemoryModelWithDescriptor:")
_sel_hexStringIdentifier = _sel("hexStringIdentifier")
_sel_compileWithQoS_options_error = _sel("compileWithQoS:options:error:")
_sel_loadWithQoS_options_error = _sel("loadWithQoS:options:error:")
_sel_evaluateWithQoS_options_request_error = _sel("evaluateWithQoS:options:request:error:")
_sel_unloadWithQoS_error = _sel("unloadWithQoS:error:")
_sel_state = _sel("state")
_sel_objectWithIOSurface = _sel("objectWithIOSurface:")
_sel_requestWithInputs = _sel(
    "requestWithInputs:inputIndices:outputs:outputIndices:"
    "weightsBuffer:perfStats:procedureIndex:"
)

# Default QoS level (matches reference: 21 = QOS_CLASS_USER_INTERACTIVE-ish)
_DEFAULT_QOS = 21


# ---------------------------------------------------------------------------
# Error extraction
# ---------------------------------------------------------------------------


def _extract_nserror(err: ObjCID) -> Optional[str]:
    """Extract error description from an NSError c_void_p, if set."""
    if err and err.value:
        desc_sel = _sel("localizedDescription")
        desc = _msg_id(err, desc_sel)
        if desc:
            return _nsstring_to_str(desc)
    return None


# ---------------------------------------------------------------------------
# ANEKernel - compiled and loaded ANE program ready for evaluation
# ---------------------------------------------------------------------------


@dataclass
class ANEKernel:
    """A compiled and loaded ANE program ready for evaluation.

    Wraps an _ANEInMemoryModel that has been compiled and loaded,
    along with its IOSurface I/O buffers and pre-built _ANERequest.
    """

    model: ObjCID  # _ANEInMemoryModel instance
    request: ObjCID  # _ANERequest instance
    input_buffers: list[IOSurfaceBuffer]
    output_buffers: list[IOSurfaceBuffer]
    tmp_dir: str
    _unloaded: bool = field(default=False, repr=False)

    @property
    def num_inputs(self) -> int:
        return len(self.input_buffers)

    @property
    def num_outputs(self) -> int:
        return len(self.output_buffers)

    def evaluate(self, qos: int = _DEFAULT_QOS) -> bool:
        """Run the ANE program. Returns True on success."""
        if self._unloaded:
            raise RuntimeError("Kernel has been unloaded")

        err = ObjCID()
        ok = _msg_bool_uint_id_id_err(
            self.model,
            _sel_evaluateWithQoS_options_request_error,
            qos,
            _nsdict_empty(),
            self.request,
            ctypes.byref(err),
        )
        if not ok:
            msg = _extract_nserror(err)
            logger.error("ANE evaluate failed: %s", msg)
            return False
        return True

    def unload(self, qos: int = _DEFAULT_QOS) -> None:
        """Unload the model from ANE and clean up temp files."""
        if self._unloaded:
            return

        err = ObjCID()
        _msg_bool_uint_err(
            self.model, _sel_unloadWithQoS_error, qos, ctypes.byref(err)
        )

        # Release IOSurface buffers
        for buf in self.input_buffers:
            buf.release()
        for buf in self.output_buffers:
            buf.release()

        # Clean up temp directory
        if self.tmp_dir and os.path.exists(self.tmp_dir):
            _rmtree(self.tmp_dir)

        self._unloaded = True

    def __del__(self) -> None:
        try:
            self.unload()
        except Exception:
            pass

    def __repr__(self) -> str:
        status = "unloaded" if self._unloaded else "loaded"
        return (
            f"ANEKernel({self.num_inputs} inputs, "
            f"{self.num_outputs} outputs, {status})"
        )


# ---------------------------------------------------------------------------
# ANEClient - main interface for compiling and running ANE programs
# ---------------------------------------------------------------------------


class ANEClient:
    """High-level client for compiling and running programs on the Apple Neural Engine.

    Usage:
        client = ANEClient()
        kernel = client.compile(
            mil_text=mil_program_string,
            weight_data=weight_blob_bytes,
            input_sizes=[in_ch * spatial * 4],
            output_sizes=[out_ch * spatial * 4],
        )
        # Write input data
        kernel.input_buffers[0].write(input_data)
        # Run
        kernel.evaluate()
        # Read output
        result = kernel.output_buffers[0].read()
        # Clean up
        kernel.unload()
    """

    def __init__(self) -> None:
        """Initialize the ANE client."""
        logger.debug("ANEClient initialized")

    def compile(
        self,
        mil_text: str | bytes,
        weight_data: Optional[bytes] = None,
        input_sizes: Optional[list[int]] = None,
        output_sizes: Optional[list[int]] = None,
        weight_path: str = "@model_path/weights/weight.bin",
        qos: int = _DEFAULT_QOS,
    ) -> ANEKernel:
        """Compile a MIL program and load it onto the ANE.

        Args:
            mil_text: MIL program text (str or bytes).
            weight_data: Raw weight blob bytes (or None for no weights).
            input_sizes: List of input buffer sizes in bytes.
            output_sizes: List of output buffer sizes in bytes.
            weight_path: Path key for weights in the weight dictionary.
                Defaults to "@model_path/weights/weight.bin".
            qos: Quality of service level (default 21).

        Returns:
            An ANEKernel ready for evaluation.
        """
        if input_sizes is None:
            raise ValueError("input_sizes is required")
        if output_sizes is None:
            raise ValueError("output_sizes is required")

        # Convert MIL text to NSData
        if isinstance(mil_text, str):
            mil_bytes = mil_text.encode("utf-8")
        else:
            mil_bytes = mil_text
        mil_nsdata = _nsdata(mil_bytes)

        # Build weight dictionary
        weight_dict: ObjCID
        if weight_data is not None:
            weight_dict = _nsmutabledict()
            # Inner dict: {"offset": @0, "data": NSData}
            inner = _nsmutabledict()
            _nsdict_set(inner, _nsstring("offset"), _nsnumber_int(0))
            _nsdict_set(inner, _nsstring("data"), _nsdata(weight_data))
            _nsdict_set(weight_dict, _nsstring(weight_path), inner)
        else:
            weight_dict = None

        # Create descriptor
        desc = _msg_id_3id(
            _ANEInMemoryModelDescriptor,
            _sel_modelWithMILText_weights_optionsPlist,
            mil_nsdata,
            weight_dict,
            None,  # optionsPlist
        )
        if not desc:
            raise RuntimeError("Failed to create _ANEInMemoryModelDescriptor")

        # Create in-memory model
        model = _msg_id_id(
            _ANEInMemoryModel,
            _sel_inMemoryModelWithDescriptor,
            desc,
        )
        if not model:
            raise RuntimeError("Failed to create _ANEInMemoryModel")

        # Get hex identifier for temp directory
        hex_id = _msg_id(model, _sel_hexStringIdentifier)
        hex_str = _nsstring_to_str(hex_id)
        tmp_dir = os.path.join(tempfile.gettempdir(), hex_str)

        # Pre-populate temp dir with MIL + weights (required by compiler)
        _mkdir_p(os.path.join(tmp_dir, "weights"))

        mil_path = os.path.join(tmp_dir, "model.mil")
        with open(mil_path, "wb") as f:
            f.write(mil_bytes)

        if weight_data is not None:
            # weight_path is like "@model_path/weights/weight.bin"
            # Strip the "@model_path/" prefix for the file path
            rel_path = weight_path.replace("@model_path/", "")
            weight_file_path = os.path.join(tmp_dir, rel_path)
            _mkdir_p(os.path.dirname(weight_file_path))
            with open(weight_file_path, "wb") as f:
                f.write(weight_data)

        # Compile
        err = ObjCID()
        ok = _msg_bool_uint_id_err(
            model, _sel_compileWithQoS_options_error,
            qos, _nsdict_empty(), ctypes.byref(err),
        )
        if not ok:
            msg = _extract_nserror(err)
            _rmtree(tmp_dir)
            raise RuntimeError(f"ANE compile failed: {msg}")

        # Load
        err = ObjCID()
        ok = _msg_bool_uint_id_err(
            model, _sel_loadWithQoS_options_error,
            qos, _nsdict_empty(), ctypes.byref(err),
        )
        if not ok:
            msg = _extract_nserror(err)
            _rmtree(tmp_dir)
            raise RuntimeError(f"ANE load failed: {msg}")

        # Create IOSurface buffers
        input_buffers = [IOSurfaceBuffer(size) for size in input_sizes]
        output_buffers = [IOSurfaceBuffer(size) for size in output_sizes]

        # Build _ANERequest
        # Wrap IOSurfaces as _ANEIOSurfaceObject
        input_wrappers = _nsmutablearray(len(input_sizes))
        input_indices = _nsmutablearray(len(input_sizes))
        for i, buf in enumerate(input_buffers):
            wrapper = _msg_id_iosurface(
                _ANEIOSurfaceObject,
                _sel_objectWithIOSurface,
                buf.ref,
            )
            _nsarray_add(input_wrappers, wrapper)
            _nsarray_add(input_indices, _nsnumber_int(i))

        output_wrappers = _nsmutablearray(len(output_sizes))
        output_indices = _nsmutablearray(len(output_sizes))
        for i, buf in enumerate(output_buffers):
            wrapper = _msg_id_iosurface(
                _ANEIOSurfaceObject,
                _sel_objectWithIOSurface,
                buf.ref,
            )
            _nsarray_add(output_wrappers, wrapper)
            _nsarray_add(output_indices, _nsnumber_int(i))

        request = _msg_id_7id(
            _ANERequest,
            _sel_requestWithInputs,
            input_wrappers,
            input_indices,
            output_wrappers,
            output_indices,
            None,  # weightsBuffer
            None,  # perfStats
            _nsnumber_int(0),  # procedureIndex
        )
        if not request:
            for buf in input_buffers + output_buffers:
                buf.release()
            _rmtree(tmp_dir)
            raise RuntimeError("Failed to create _ANERequest")

        logger.debug(
            "ANE kernel compiled: %d inputs, %d outputs, tmp=%s",
            len(input_sizes), len(output_sizes), tmp_dir,
        )

        return ANEKernel(
            model=model,
            request=request,
            input_buffers=input_buffers,
            output_buffers=output_buffers,
            tmp_dir=tmp_dir,
        )

    def compile_conv(
        self,
        weights: "np.ndarray",
        in_ch: int,
        out_ch: int,
        spatial: int,
    ) -> ANEKernel:
        """Compile a single conv (linear layer) kernel with baked weights.

        This is the most common pattern: a 1x1 conv with fp16 weights
        baked into the program as a BLOBFILE constant.

        Args:
            weights: Weight matrix [out_ch, in_ch] as float32 numpy array.
            in_ch: Number of input channels.
            out_ch: Number of output channels.
            spatial: Spatial dimension (sequence length).

        Returns:
            ANEKernel with 1 input [1, in_ch, 1, spatial] and
            1 output [1, out_ch, 1, spatial], both fp32.
        """
        from .mil_compiler import build_conv_program, build_single_weight_blob

        weight_blob, offset = build_single_weight_blob(weights)
        mil_text = build_conv_program(in_ch, out_ch, spatial, weight_offset=offset)

        in_bytes = in_ch * spatial * 4  # fp32
        out_bytes = out_ch * spatial * 4  # fp32

        return self.compile(
            mil_text=mil_text,
            weight_data=weight_blob,
            input_sizes=[in_bytes],
            output_sizes=[out_bytes],
        )

    def compile_multi_weight(
        self,
        mil_text: str,
        weight_blobs: dict[str, bytes],
        input_sizes: list[int],
        output_sizes: list[int],
        qos: int = _DEFAULT_QOS,
    ) -> ANEKernel:
        """Compile a MIL program with multiple weight files.

        Args:
            mil_text: MIL program text.
            weight_blobs: Dict mapping relative paths (e.g. "weights/weight.bin")
                to raw bytes.
            input_sizes: Input buffer sizes in bytes.
            output_sizes: Output buffer sizes in bytes.
            qos: Quality of service level.

        Returns:
            An ANEKernel ready for evaluation.
        """
        if isinstance(mil_text, str):
            mil_bytes = mil_text.encode("utf-8")
        else:
            mil_bytes = mil_text
        mil_nsdata = _nsdata(mil_bytes)

        # Build weights dictionary for the descriptor
        weight_dict = _nsmutabledict()
        for rel_path, data in weight_blobs.items():
            full_key = f"@model_path/{rel_path}"
            inner = _nsmutabledict()
            _nsdict_set(inner, _nsstring("offset"), _nsnumber_int(0))
            _nsdict_set(inner, _nsstring("data"), _nsdata(data))
            _nsdict_set(weight_dict, _nsstring(full_key), inner)

        # Create descriptor
        desc = _msg_id_3id(
            _ANEInMemoryModelDescriptor,
            _sel_modelWithMILText_weights_optionsPlist,
            mil_nsdata,
            weight_dict if weight_blobs else None,
            None,
        )
        if not desc:
            raise RuntimeError("Failed to create descriptor with multi-weight")

        model = _msg_id_id(
            _ANEInMemoryModel, _sel_inMemoryModelWithDescriptor, desc,
        )
        if not model:
            raise RuntimeError("Failed to create model with multi-weight")

        hex_id = _msg_id(model, _sel_hexStringIdentifier)
        hex_str = _nsstring_to_str(hex_id)
        tmp_dir = os.path.join(tempfile.gettempdir(), hex_str)

        # Write MIL + all weight files to temp dir
        _mkdir_p(os.path.join(tmp_dir, "weights"))
        with open(os.path.join(tmp_dir, "model.mil"), "wb") as f:
            f.write(mil_bytes)
        for rel_path, data in weight_blobs.items():
            file_path = os.path.join(tmp_dir, rel_path)
            _mkdir_p(os.path.dirname(file_path))
            with open(file_path, "wb") as f:
                f.write(data)

        # Compile + load
        err = ObjCID()
        ok = _msg_bool_uint_id_err(
            model, _sel_compileWithQoS_options_error,
            qos, _nsdict_empty(), ctypes.byref(err),
        )
        if not ok:
            msg = _extract_nserror(err)
            _rmtree(tmp_dir)
            raise RuntimeError(f"ANE compile failed: {msg}")

        err = ObjCID()
        ok = _msg_bool_uint_id_err(
            model, _sel_loadWithQoS_options_error,
            qos, _nsdict_empty(), ctypes.byref(err),
        )
        if not ok:
            msg = _extract_nserror(err)
            _rmtree(tmp_dir)
            raise RuntimeError(f"ANE load failed: {msg}")

        # Create I/O and request (same as compile())
        input_buffers = [IOSurfaceBuffer(size) for size in input_sizes]
        output_buffers = [IOSurfaceBuffer(size) for size in output_sizes]

        input_wrappers = _nsmutablearray(len(input_sizes))
        input_indices = _nsmutablearray(len(input_sizes))
        for i, buf in enumerate(input_buffers):
            wrapper = _msg_id_iosurface(
                _ANEIOSurfaceObject, _sel_objectWithIOSurface, buf.ref,
            )
            _nsarray_add(input_wrappers, wrapper)
            _nsarray_add(input_indices, _nsnumber_int(i))

        output_wrappers = _nsmutablearray(len(output_sizes))
        output_indices = _nsmutablearray(len(output_sizes))
        for i, buf in enumerate(output_buffers):
            wrapper = _msg_id_iosurface(
                _ANEIOSurfaceObject, _sel_objectWithIOSurface, buf.ref,
            )
            _nsarray_add(output_wrappers, wrapper)
            _nsarray_add(output_indices, _nsnumber_int(i))

        request = _msg_id_7id(
            _ANERequest, _sel_requestWithInputs,
            input_wrappers, input_indices,
            output_wrappers, output_indices,
            None, None, _nsnumber_int(0),
        )
        if not request:
            for buf in input_buffers + output_buffers:
                buf.release()
            _rmtree(tmp_dir)
            raise RuntimeError("Failed to create _ANERequest")

        return ANEKernel(
            model=model,
            request=request,
            input_buffers=input_buffers,
            output_buffers=output_buffers,
            tmp_dir=tmp_dir,
        )
