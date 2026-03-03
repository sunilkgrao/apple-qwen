#!/usr/bin/env python3
"""ANE Hardware Probe - validates full ANE lifecycle on this machine.

Tests:
  1. dlopen AppleNeuralEngine.framework
  2. Verify all 6 ObjC classes exist
  3. Build trivial MIL program (4->4 identity conv, fp16 only)
  4. Create weight blob with identity matrix
  5. Compile on ANE
  6. Write known input to IOSurface (with ANE channel stride)
  7. Evaluate on ANE
  8. Read output from IOSurface
  9. Verify correctness (identity: output == input within fp16 tolerance)

Key findings on macOS 26 / M3 Max:
  - coremlc version strings must match system: 3520.4.1 / 3520.5.1
  - MIL programs should use fp16 I/O (no cast ops needed)
  - ANE IOSurface uses 64-byte stride per channel
  - Minimum buffer size ~256 bytes (4 channels * 64 bytes)
"""

import os
import sys
import time
import ctypes
import ctypes.util
import traceback

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = "PASS"
FAIL = "FAIL"

# ANE uses 64-byte stride per channel (32 fp16 values).
ANE_CHANNEL_STRIDE_BYTES = 64
ANE_CHANNEL_STRIDE_FP16 = ANE_CHANNEL_STRIDE_BYTES // 2  # 32

results = []


def report(step: str, passed: bool, detail: str = ""):
    tag = PASS if passed else FAIL
    msg = f"  [{tag}] {step}"
    if detail:
        msg += f" -- {detail}"
    print(msg)
    results.append((step, passed, detail))


def build_fp16_conv_mil(in_ch: int, out_ch: int, spatial: int, weight_offset: int) -> str:
    """Build a fp16-only MIL program (no cast ops) for ANE on macOS 26.

    Input:  fp16 [1, in_ch, 1, spatial]
    Weight: fp16 [out_ch, in_ch, 1, 1] from BLOBFILE
    Output: fp16 [1, out_ch, 1, spatial]
    """
    bi = (
        '[buildInfo = dict<string, string>({{'
        '"coremlc-component-MIL", "3520.4.1"}, '
        '{"coremlc-version", "3520.5.1"}, '
        '{"coremltools-component-milinternal", ""}, '
        '{"coremltools-version", "9.0"}'
        '})]'
    )
    return (
        f'program(1.3)\n{bi}\n'
        '{\n'
        f'    func main<ios18>(tensor<fp16, [1, {in_ch}, 1, {spatial}]> x) {{\n'
        f'            string pad_type = const()[name = string("pad_type"), val = string("valid")];\n'
        f'            tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];\n'
        f'            tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
        f'            tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];\n'
        f'            int32 groups = const()[name = string("groups"), val = int32(1)];\n'
        f'            tensor<fp16, [{out_ch}, {in_ch}, 1, 1]> W = const()[name = string("W"), val = tensor<fp16, [{out_ch}, {in_ch}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({weight_offset})))];\n'
        f'            tensor<fp16, [1, {out_ch}, 1, {spatial}]> out = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pad_type, strides = strides, weight = W, x = x)[name = string("conv")];\n'
        f'        }} -> (out);\n'
        '}\n'
    )


# -----------------------------------------------------------------------
# Step 1: dlopen check
# -----------------------------------------------------------------------
def probe_dlopen() -> bool:
    """Load AppleNeuralEngine.framework via ctypes."""
    print("\n[Step 1] dlopen AppleNeuralEngine.framework")
    path = (
        "/System/Library/PrivateFrameworks/"
        "AppleNeuralEngine.framework/AppleNeuralEngine"
    )
    try:
        handle = ctypes.cdll.LoadLibrary(path)
        report("dlopen", True, f"handle={handle}")
        return True
    except OSError as e:
        report("dlopen", False, str(e))
        return False


# -----------------------------------------------------------------------
# Step 2: ObjC class verification
# -----------------------------------------------------------------------
def probe_classes() -> bool:
    """Check all 6 ObjC classes exist."""
    print("\n[Step 2] ObjC class verification")
    libobjc_path = ctypes.util.find_library("objc") or "/usr/lib/libobjc.dylib"
    libobjc = ctypes.cdll.LoadLibrary(libobjc_path)
    libobjc.objc_getClass.restype = ctypes.c_void_p
    libobjc.objc_getClass.argtypes = [ctypes.c_char_p]

    classes = [
        "_ANEInMemoryModelDescriptor",
        "_ANEInMemoryModel",
        "_ANERequest",
        "_ANEIOSurfaceObject",
        "_ANEClient",
        "_ANEModel",
    ]

    all_ok = True
    for cls_name in classes:
        ptr = libobjc.objc_getClass(cls_name.encode("utf-8"))
        found = ptr is not None and ptr != 0
        report(f"class {cls_name}", found, f"ptr=0x{ptr:x}" if found else "NOT FOUND")
        if not found:
            all_ok = False

    return all_ok


# -----------------------------------------------------------------------
# Steps 3-9: Build, compile, run, verify
# -----------------------------------------------------------------------
def probe_compile_and_run() -> bool:
    """Build MIL program, compile on ANE, run identity test."""
    import numpy as np

    kernel = None
    try:
        in_ch = 4
        out_ch = 4
        spatial = 1

        # Step 3: Build MIL program
        print("\n[Step 3] Build fp16-only MIL program (4->4 identity conv, spatial=1)")
        from ane_train.core.mil_compiler import build_single_weight_blob

        W = np.eye(in_ch, dtype=np.float32)
        print(f"  Weight matrix: {W.shape} identity")

        # Step 4: Create weight blob
        print("\n[Step 4] Create weight blob")
        weight_blob, data_offset = build_single_weight_blob(W)
        # On macOS 26, ANE compiler expects BLOBFILE offset to point at the
        # chunk header (64 bytes into the blob), not the raw data (128 bytes).
        chunk_offset = 64  # global_header_size
        report("weight blob", True,
               f"{len(weight_blob)} bytes, data_offset={data_offset}, chunk_offset={chunk_offset}")

        mil_text = build_fp16_conv_mil(in_ch, out_ch, spatial, weight_offset=chunk_offset)
        report("MIL program", True, f"{len(mil_text)} chars (fp16 I/O, no cast ops)")

        # Step 5: Compile on ANE
        print("\n[Step 5] Compile and load on ANE")
        from ane_train.core.ane_client import ANEClient

        client = ANEClient()

        # Buffer size: channels * 64 bytes stride, minimum 256
        buf_size = max(in_ch * ANE_CHANNEL_STRIDE_BYTES, 256)

        kernel = client.compile(
            mil_text=mil_text,
            weight_data=weight_blob,
            input_sizes=[buf_size],
            output_sizes=[buf_size],
        )
        report("compile+load", True, repr(kernel))

        # Step 6: Write input data with ANE channel stride layout
        print("\n[Step 6] Write input to IOSurface (ANE channel stride, fp16)")
        input_values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)

        kernel.input_buffers[0].zero()
        buf_array = np.zeros(buf_size // 2, dtype=np.float16)
        for ch in range(in_ch):
            buf_array[ch * ANE_CHANNEL_STRIDE_FP16] = input_values[ch]
        kernel.input_buffers[0].write(buf_array.tobytes())
        report("write input", True, f"input={input_values.tolist()}, stride={ANE_CHANNEL_STRIDE_BYTES}B/ch")

        # Step 7: Evaluate on ANE
        print("\n[Step 7] Evaluate on ANE")
        start = time.perf_counter()
        ok = kernel.evaluate()
        latency_ms = (time.perf_counter() - start) * 1000
        report("evaluate", ok, f"latency={latency_ms:.3f}ms")
        if not ok:
            return False

        # Step 8: Read output with ANE channel stride layout
        print("\n[Step 8] Read output from IOSurface (ANE channel stride, fp16)")
        raw_out = kernel.output_buffers[0].read()
        out_array = np.frombuffer(raw_out, dtype=np.float16)
        output_values = np.array([
            float(out_array[ch * ANE_CHANNEL_STRIDE_FP16]) for ch in range(out_ch)
        ], dtype=np.float32)
        report("read output", True, f"output={output_values.tolist()}")

        # Step 9: Verify correctness
        print("\n[Step 9] Verify correctness (identity: output ~= input)")
        expected = input_values.astype(np.float32)
        max_err = float(np.max(np.abs(output_values - expected)))
        tol = 1e-2  # generous for fp16
        correct = max_err < tol
        report(
            "correctness",
            correct,
            f"max_abs_error={max_err:.6f}, tolerance={tol}, "
            f"expected={expected.tolist()}, got={output_values.tolist()}",
        )
        return correct

    except Exception as e:
        report("compile_and_run", False, f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return False
    finally:
        # Cleanup
        if kernel is not None:
            try:
                kernel.unload()
                print("\n  [cleanup] kernel unloaded")
            except Exception as e:
                print(f"\n  [cleanup] unload failed: {e}")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    print("=" * 60)
    print("ANE Hardware Probe")
    print("=" * 60)

    import platform
    print(f"Platform: {platform.platform()}")
    print(f"Python:   {sys.version}")
    print(f"Arch:     {platform.machine()}")

    step1 = probe_dlopen()
    step2 = probe_classes()

    if not step1:
        print("\n" + "=" * 60)
        print("ANE PROBE: FAILED -- framework did not load")
        print("=" * 60)
        sys.exit(1)

    step3_9 = probe_compile_and_run()

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"  Total: {total}  Passed: {passed}  Failed: {failed}")

    if failed > 0:
        print("\nFailed steps:")
        for step, ok, detail in results:
            if not ok:
                print(f"  - {step}: {detail}")

    print()
    if failed == 0 and step3_9:
        print("ANE PROBE: ALL TESTS PASSED")
        sys.exit(0)
    else:
        print("ANE PROBE: FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
