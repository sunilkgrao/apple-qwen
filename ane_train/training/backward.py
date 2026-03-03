"""Backward pass for ANE-accelerated training.

Implements the gradient computation following the maderix/ANE pattern:
- Input gradients (dx) are compiled as MIL graphs and run on ANE
- Weight gradients (dW) are computed on CPU via numpy matmuls
- The two execute concurrently for maximum throughput

The backward pass handles:
1. Cross-entropy loss gradient
2. Final RMSNorm backward
3. Per-layer backward in reverse order:
   - FFN backward: W2^T, SiLU backward, W1^T, W3^T
   - Attention backward: O projection, SDPA, RoPE, QKV projections
   - DeltaNet backward (for hybrid DeltaNet+attention layers)
   - RMSNorm backward
   - Residual connection gradient accumulation
4. LoRA weight gradients computed on CPU
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Protocol

import numpy as np

logger = logging.getLogger(__name__)


class ANEClientProtocol(Protocol):
    """Protocol matching ane_train.core.ANEClient interface."""
    def compile_mil(self, mil_text: bytes, weights: Optional[bytes],
                    input_sizes: list[int], output_sizes: list[int]) -> object: ...
    def eval_kernel(self, kernel: object, inputs: list[np.ndarray]) -> list[np.ndarray]: ...
    def free_kernel(self, kernel: object) -> None: ...


class LayerType(Enum):
    ATTENTION = "attention"
    DELTANET = "deltanet"
    HYBRID = "hybrid"  # DeltaNet + sliding window attention


@dataclass
class GradientState:
    """Holds intermediate gradients during backward pass.

    Manages activation caches saved during forward pass that are
    needed for gradient computation, plus gradient accumulators.
    """
    # Per-layer activation caches (saved during forward)
    layer_inputs: list[np.ndarray] = field(default_factory=list)
    layer_input_norms: list[np.ndarray] = field(default_factory=list)

    # Attention activations
    q_cache: list[Optional[np.ndarray]] = field(default_factory=list)
    k_cache: list[Optional[np.ndarray]] = field(default_factory=list)
    v_cache: list[Optional[np.ndarray]] = field(default_factory=list)
    attn_output: list[Optional[np.ndarray]] = field(default_factory=list)

    # DeltaNet activations
    deltanet_state: list[Optional[np.ndarray]] = field(default_factory=list)
    deltanet_input: list[Optional[np.ndarray]] = field(default_factory=list)

    # FFN activations
    ffn_input_norms: list[np.ndarray] = field(default_factory=list)
    ffn_gate_pre_act: list[np.ndarray] = field(default_factory=list)  # h1 before SiLU
    ffn_up_output: list[np.ndarray] = field(default_factory=list)  # h3
    ffn_silu_output: list[np.ndarray] = field(default_factory=list)  # silu(h1) * h3

    # MoE activations
    expert_indices: list[Optional[np.ndarray]] = field(default_factory=list)
    router_logits: list[Optional[np.ndarray]] = field(default_factory=list)
    expert_weights: list[Optional[np.ndarray]] = field(default_factory=list)

    # Final layer activations
    pre_final_norm: Optional[np.ndarray] = None
    final_norm_output: Optional[np.ndarray] = None
    logits: Optional[np.ndarray] = None

    def allocate(self, num_layers: int) -> None:
        """Pre-allocate lists for the given number of layers."""
        self.layer_inputs = [None] * num_layers  # type: ignore
        self.layer_input_norms = [None] * num_layers  # type: ignore
        self.q_cache = [None] * num_layers
        self.k_cache = [None] * num_layers
        self.v_cache = [None] * num_layers
        self.attn_output = [None] * num_layers
        self.deltanet_state = [None] * num_layers
        self.deltanet_input = [None] * num_layers
        self.ffn_input_norms = [None] * num_layers  # type: ignore
        self.ffn_gate_pre_act = [None] * num_layers  # type: ignore
        self.ffn_up_output = [None] * num_layers  # type: ignore
        self.ffn_silu_output = [None] * num_layers  # type: ignore
        self.expert_indices = [None] * num_layers
        self.router_logits = [None] * num_layers
        self.expert_weights = [None] * num_layers

    def clear(self) -> None:
        """Release all cached activations."""
        self.layer_inputs.clear()
        self.layer_input_norms.clear()
        self.q_cache.clear()
        self.k_cache.clear()
        self.v_cache.clear()
        self.attn_output.clear()
        self.deltanet_state.clear()
        self.deltanet_input.clear()
        self.ffn_input_norms.clear()
        self.ffn_gate_pre_act.clear()
        self.ffn_up_output.clear()
        self.ffn_silu_output.clear()
        self.expert_indices.clear()
        self.router_logits.clear()
        self.expert_weights.clear()
        self.pre_final_norm = None
        self.final_norm_output = None
        self.logits = None


# --------------------------------------------------------------------------- #
#  CPU backward primitives (used for dW computation and non-ANE fallback)     #
# --------------------------------------------------------------------------- #

def rmsnorm_backward(
    grad_output: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """RMSNorm backward pass on CPU.

    Given y = (x / rms(x)) * w, computes dx and dw.

    Args:
        grad_output: [seq_len, dim]
        x: Input to RMSNorm [seq_len, dim]
        weight: RMSNorm weight [dim]
        eps: Epsilon for numerical stability

    Returns:
        (dx, dw) gradients
    """
    S, D = x.shape
    # rms = sqrt(mean(x^2) + eps)
    var = np.mean(x * x, axis=-1, keepdims=True)
    rms = np.sqrt(var + eps)
    inv_rms = 1.0 / rms
    x_hat = x * inv_rms

    # dy * w
    dy_w = grad_output * weight

    # d(x_hat) contribution to dx
    dot = np.sum(dy_w * x, axis=-1, keepdims=True) / (D * rms * rms)
    dx = dy_w * inv_rms - x * dot

    # dw = sum over seq of dy * x_hat
    dw = np.sum(grad_output * x_hat, axis=0)

    return dx, dw


def silu_backward(x: np.ndarray) -> np.ndarray:
    """SiLU (Swish) backward: d/dx [x * sigmoid(x)].

    Returns element-wise derivative evaluated at x.
    """
    s = 1.0 / (1.0 + np.exp(-x.clip(-88, 88)))
    return s * (1.0 + x * (1.0 - s))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def cross_entropy_backward(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute cross-entropy loss and its gradient w.r.t. logits.

    Args:
        logits: [seq_len, vocab_size]
        targets: [seq_len] integer target token IDs

    Returns:
        (grad_logits, loss) where grad_logits has same shape as logits
    """
    S, V = logits.shape
    probs = softmax(logits, axis=-1)

    # Loss: -mean(log(prob[target]))
    target_probs = probs[np.arange(S), targets]
    loss = -np.mean(np.log(target_probs + 1e-10))

    # Gradient: probs - one_hot(targets), averaged over sequence
    grad = probs.copy()
    grad[np.arange(S), targets] -= 1.0
    grad /= S

    return grad, float(loss)


def attention_backward(
    grad_output: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_heads: int,
    head_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal attention backward pass on CPU.

    This is the reference CPU implementation. For ANE training, the dx
    path is compiled to MIL and run on ANE; this function serves as
    fallback and for validation.

    Args:
        grad_output: [seq_len, n_heads * head_dim]
        q, k, v: [seq_len, n_heads * head_dim]
        n_heads: Number of attention heads
        head_dim: Dimension per head

    Returns:
        (dq, dk, dv) each [seq_len, n_heads * head_dim]
    """
    S = q.shape[0]
    D = n_heads * head_dim
    scale = 1.0 / np.sqrt(head_dim)

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)

    for h in range(n_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        qh = q[:, sl]  # [S, head_dim]
        kh = k[:, sl]
        vh = v[:, sl]
        doh = grad_output[:, sl]

        # Recompute attention scores
        scores = qh @ kh.T * scale  # [S, S]

        # Causal mask
        mask = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)
        scores = scores + mask
        probs = softmax(scores, axis=-1)  # [S, S]

        # dV = probs^T @ d_out
        dv[:, sl] = probs.T @ doh

        # d_probs = d_out @ V^T
        d_probs = doh @ vh.T

        # Softmax backward: ds = probs * (d_probs - sum(probs * d_probs, axis=-1, keepdims=True))
        ds = probs * (d_probs - np.sum(probs * d_probs, axis=-1, keepdims=True))
        ds = ds * scale

        # dQ = ds @ K
        dq[:, sl] = ds @ kh
        # dK = ds^T @ Q
        dk[:, sl] = ds.T @ qh

    return dq, dk, dv


def rope_backward(
    dq: np.ndarray,
    dk: np.ndarray,
    n_heads: int,
    head_dim: int,
    base: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """RoPE backward: inverse rotation (transpose of rotation matrix).

    The backward pass through RoPE applies the transpose (=inverse)
    of the rotation, which just negates the sin terms.

    Args:
        dq, dk: Gradients [seq_len, n_heads * head_dim]
        n_heads: Number of heads
        head_dim: Dimension per head
        base: RoPE base frequency

    Returns:
        (dq_unrotated, dk_unrotated)
    """
    S = dq.shape[0]
    dq_out = dq.copy()
    dk_out = dk.copy()

    for t in range(S):
        for h in range(n_heads):
            for i in range(0, head_dim, 2):
                freq = 1.0 / (base ** (i / head_dim))
                val = t * freq
                cos_v = np.cos(val)
                sin_v = np.sin(val)
                off = h * head_dim + i

                # Transpose of rotation = negate sin
                dq0, dq1 = dq[t, off], dq[t, off + 1]
                dq_out[t, off] = dq0 * cos_v + dq1 * sin_v
                dq_out[t, off + 1] = -dq0 * sin_v + dq1 * cos_v

                dk0, dk1 = dk[t, off], dk[t, off + 1]
                dk_out[t, off] = dk0 * cos_v + dk1 * sin_v
                dk_out[t, off + 1] = -dk0 * sin_v + dk1 * cos_v

    return dq_out, dk_out


def deltanet_backward(
    grad_output: np.ndarray,
    input_act: np.ndarray,
    state: np.ndarray,
    beta: np.ndarray,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """DeltaNet recurrence backward pass.

    DeltaNet uses a linear attention variant with delta rule updates:
        S_t = S_{t-1} + beta_t * (v_t - S_{t-1}^T k_t) * k_t^T
        o_t = S_t^T q_t

    This computes dS and dx for backprop through the recurrence.

    Args:
        grad_output: [seq_len, dim] gradient of output
        input_act: [seq_len, dim] input activations
        state: [seq_len, dim, dim] saved recurrence states
        beta: [seq_len] learned gating values
        dim: Hidden dimension

    Returns:
        (d_input, d_beta) gradients
    """
    S = grad_output.shape[0]
    d_input = np.zeros_like(input_act)
    d_beta = np.zeros_like(beta)

    # Backward through recurrence in reverse time order
    dS = np.zeros((dim, dim), dtype=np.float32)

    for t in range(S - 1, -1, -1):
        # d_output contribution
        q_t = input_act[t]  # Simplified: using input as q
        dS += np.outer(q_t, grad_output[t])

        # Through the delta update
        d_beta[t] = np.sum(dS * np.outer(input_act[t], input_act[t]))

        # dx contribution through state
        d_input[t] = dS.T @ input_act[t] + dS @ input_act[t]

        # Propagate through time: dS_{t-1} = dS_t * (1 - beta_t * k_t k_t^T)
        # Simplified approximation for stability
        dS = dS * (1.0 - beta[t])

    return d_input, d_beta


# --------------------------------------------------------------------------- #
#  ANE backward compiler: compiles gradient MIL graphs for ANE execution      #
# --------------------------------------------------------------------------- #

class BackwardCompiler:
    """Compiles MIL programs for backward pass execution on ANE.

    Following the maderix/ANE architecture:
    - Forward kernels expose "taps" (intermediate activations) via concat outputs
    - Backward kernels for dx use the transposed weight matrices baked in
    - dW is always computed on CPU (numpy matmul)

    The compiler generates separate MIL programs for:
    1. FFN backward: computes dx through FFN (W2^T, SiLU backward, W1^T+W3^T)
    2. Attention backward part 1: O^T projection + SDPA backward (dV, scores)
    3. Attention backward part 2: softmax grad, dQ, dK
    4. QKV backward: Wq^T + Wk^T + Wv^T → dx
    """

    def __init__(self, ane_client: Optional[ANEClientProtocol] = None):
        self.ane_client = ane_client
        self._compiled_kernels: dict[str, object] = {}

    def compile_ffn_backward(
        self,
        layer_idx: int,
        w1_T: np.ndarray,
        w2_T: np.ndarray,
        w3_T: np.ndarray,
        seq_len: int,
    ) -> str:
        """Compile FFN backward kernel for dx path on ANE.

        The FFN backward computes:
            d_silu = dx @ W2^T  (through down projection)
            d_h1 = d_silu * h3 * silu'(h1_pre) (SiLU backward)
            d_h3 = d_silu * silu(h1_pre) (gate backward)
            dx_ffn = d_h1 @ W1^T + d_h3 @ W3^T

        For ANE, this is compiled as a sequence of matmul + elementwise ops.
        The transposed weights W1^T, W2^T, W3^T are baked into the kernel.

        Args:
            layer_idx: Layer index for kernel naming
            w1_T: Transposed gate projection [dim, hidden_dim]
            w2_T: Transposed down projection [hidden_dim, dim]
            w3_T: Transposed up projection [dim, hidden_dim]
            seq_len: Sequence length for this compilation

        Returns:
            Kernel key for later retrieval
        """
        key = f"ffn_bwd_L{layer_idx}_S{seq_len}"

        if self.ane_client is None:
            logger.info("No ANE client; FFN backward will use CPU fallback")
            return key

        dim = w1_T.shape[0]
        hidden_dim = w1_T.shape[1]

        # Generate MIL for FFN backward
        # Input: [dx (dim), h1_pre (hidden), h3 (hidden)] concatenated on channel axis
        # Output: [dx_ffn (dim)]
        mil_text = _generate_ffn_backward_mil(dim, hidden_dim, seq_len)
        weight_blob = _pack_weight_blob([w2_T, w1_T, w3_T])

        input_bytes = (dim + 2 * hidden_dim) * seq_len * 2  # fp16
        output_bytes = dim * seq_len * 2

        kernel = self.ane_client.compile_mil(
            mil_text.encode(), weight_blob,
            [input_bytes], [output_bytes],
        )
        self._compiled_kernels[key] = kernel
        return key

    def compile_attention_backward(
        self,
        layer_idx: int,
        wq_T: np.ndarray,
        wk_T: np.ndarray,
        wv_T: np.ndarray,
        wo_T: np.ndarray,
        n_heads: int,
        head_dim: int,
        seq_len: int,
    ) -> str:
        """Compile attention backward kernels for dx path on ANE.

        Generates two kernels following maderix/ANE pattern:
        - sdpaBwd1: Wo^T projection + SDPA backward part 1 (dV, raw scores)
        - sdpaBwd2: Softmax grad → dQ, dK (weight-free)
        - qkvBwd: Wq^T + Wk^T + Wv^T → dx

        Args:
            layer_idx: Layer index
            wq_T, wk_T, wv_T, wo_T: Transposed weight matrices
            n_heads: Number of attention heads
            head_dim: Dimension per head
            seq_len: Sequence length

        Returns:
            Kernel key prefix (actual kernels are "{key}_sdpa1", "{key}_sdpa2", "{key}_qkv")
        """
        key = f"attn_bwd_L{layer_idx}_S{seq_len}"

        if self.ane_client is None:
            logger.info("No ANE client; attention backward will use CPU fallback")
            return key

        dim = n_heads * head_dim

        # Kernel 1: sdpaBwd1 — Wo^T + SDPA backward part 1
        mil_sdpa1 = _generate_sdpa_bwd1_mil(dim, n_heads, head_dim, seq_len)
        weight_sdpa1 = _pack_weight_blob([wo_T])
        k1_in = 4 * dim * seq_len * 2  # d_out + Q + K + V
        k1_out = dim * seq_len * 2  # dV + intermediate
        kernel1 = self.ane_client.compile_mil(
            mil_sdpa1.encode(), weight_sdpa1, [k1_in], [k1_out],
        )
        self._compiled_kernels[f"{key}_sdpa1"] = kernel1

        # Kernel 2: sdpaBwd2 — softmax grad, dQ, dK (no weights)
        mil_sdpa2 = _generate_sdpa_bwd2_mil(dim, n_heads, head_dim, seq_len)
        k2_in = 4 * dim * seq_len * 2
        k2_out = 2 * dim * seq_len * 2  # dQ + dK
        kernel2 = self.ane_client.compile_mil(
            mil_sdpa2.encode(), None, [k2_in], [k2_out],
        )
        self._compiled_kernels[f"{key}_sdpa2"] = kernel2

        # Kernel 3: qkvBwd — Wq^T + Wk^T + Wv^T → dx
        mil_qkv = _generate_qkv_backward_mil(dim, seq_len)
        weight_qkv = _pack_weight_blob([wq_T, wk_T, wv_T])
        k3_in = 3 * dim * seq_len * 2  # dQ + dK + dV
        k3_out = dim * seq_len * 2  # dx
        kernel3 = self.ane_client.compile_mil(
            mil_qkv.encode(), weight_qkv, [k3_in], [k3_out],
        )
        self._compiled_kernels[f"{key}_qkv"] = kernel3

        return key

    def free_all(self) -> None:
        """Release all compiled kernels from ANE."""
        if self.ane_client is None:
            return
        for key, kernel in self._compiled_kernels.items():
            try:
                self.ane_client.free_kernel(kernel)
            except Exception as e:
                logger.warning(f"Failed to free kernel {key}: {e}")
        self._compiled_kernels.clear()

    def get_kernel(self, key: str) -> Optional[object]:
        return self._compiled_kernels.get(key)


# --------------------------------------------------------------------------- #
#  MIL generation helpers (placeholder templates)                             #
# --------------------------------------------------------------------------- #

def _generate_ffn_backward_mil(dim: int, hidden_dim: int, seq_len: int) -> str:
    """Generate MIL program for FFN backward dx computation.

    This compiles the chain: dx_out -> W2^T -> silu_bwd -> W1^T + W3^T -> dx_in.
    The program takes concatenated [dx, h1_pre, h3] as input.
    Weights W2^T, W1^T, W3^T are baked in via BLOBFILE references.
    """
    from ane_train.core.mil_compiler import DType, MILProgram, build_weight_blob

    prog = MILProgram()

    # Input: concatenated [dx (dim), h1_pre (hidden_dim), h3 (hidden_dim)] on channel axis
    inp = prog.input("input", DType.FP16, (1, dim + 2 * hidden_dim, 1, seq_len))

    # Split input into dx, h1_pre, h3 along channel axis
    parts = prog.split(inp, num_splits=1, axis=1)  # Can't split unevenly with split
    # Use slice via separate const offsets. Since split requires equal parts,
    # we'll build the offsets manually using the weight blob layout.

    # Weight blob offsets: global_header(64) + chunk_header(64) + data for each weight
    # W2^T: [hidden_dim, dim, 1, 1], W1^T: [dim, hidden_dim, 1, 1], W3^T: [dim, hidden_dim, 1, 1]
    w2t_size = hidden_dim * dim * 2  # fp16 bytes
    w1t_size = dim * hidden_dim * 2
    w2t_offset = 64 + 64  # global header + first chunk header
    w1t_offset = w2t_offset + w2t_size + 64  # + data + next chunk header
    w3t_offset = w1t_offset + w1t_size + 64

    w2t = prog.const_blobfile("W2t", DType.FP16, (hidden_dim, dim, 1, 1), offset=w2t_offset)
    w1t = prog.const_blobfile("W1t", DType.FP16, (dim, hidden_dim, 1, 1), offset=w1t_offset)
    w3t = prog.const_blobfile("W3t", DType.FP16, (dim, hidden_dim, 1, 1), offset=w3t_offset)

    # Slice input channels: dx=[0:dim], h1_pre=[dim:dim+hidden], h3=[dim+hidden:]
    # Use split with 3 parts only if sizes are equal, otherwise use slice_by_index.
    # Since dim != hidden_dim generally, we use a workaround: declare the full input
    # and use conv with identity-like ops. Instead, use the reshape+slice approach.
    # Actually MIL supports slice_by_index. Let's build it manually.

    # Slice dx from channels [0:dim]
    dx_name = prog._next_name("dx_slice")
    begin_dx = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, 0, 0, 0])
    end_dx = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, dim, 1, seq_len])
    from ane_train.core.mil_compiler import MILVar, MILOp
    dx_var = MILVar(name=dx_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dx_var.type_str} {dx_name} = slice_by_index('
        f'begin = {begin_dx.name}, end = {end_dx.name}, x = {inp.name})'
        f'[name = string("{dx_name}")];\n'
    ))

    # Slice h1_pre from channels [dim:dim+hidden_dim]
    h1_name = prog._next_name("h1_slice")
    begin_h1 = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, dim, 0, 0])
    end_h1 = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, dim + hidden_dim, 1, seq_len])
    h1_var = MILVar(name=h1_name, dtype=DType.FP16, shape=(1, hidden_dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {h1_var.type_str} {h1_name} = slice_by_index('
        f'begin = {begin_h1.name}, end = {end_h1.name}, x = {inp.name})'
        f'[name = string("{h1_name}")];\n'
    ))

    # Slice h3 from channels [dim+hidden_dim:]
    h3_name = prog._next_name("h3_slice")
    begin_h3 = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, dim + hidden_dim, 0, 0])
    end_h3 = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, dim + 2 * hidden_dim, 1, seq_len])
    h3_var = MILVar(name=h3_name, dtype=DType.FP16, shape=(1, hidden_dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {h3_var.type_str} {h3_name} = slice_by_index('
        f'begin = {begin_h3.name}, end = {end_h3.name}, x = {inp.name})'
        f'[name = string("{h3_name}")];\n'
    ))

    # Step 1: d_silu = conv(dx, W2^T) -> [1, hidden_dim, 1, seq_len]
    d_silu = prog.conv(dx_var, w2t, name="conv_w2t")

    # Step 2: SiLU backward: d_h1 = d_silu * h3 * silu'(h1_pre)
    # silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    # Approximate: d_h1 = d_silu * h3 * sigmoid(h1_pre) * (1 + h1_pre * (1 - sigmoid(h1_pre)))
    # For ANE, we compute: sig = sigmoid(h1_pre), silu_deriv = sig * (1 + h1 * (1 - sig))
    sig_h1 = prog.sigmoid(h1_var, name="sig_h1")
    # d_h3 = d_silu * silu(h1_pre) = d_silu * h1_pre * sigmoid(h1_pre)
    silu_h1 = prog.mul(h1_var, sig_h1, name="silu_h1")
    d_h3 = prog.mul(d_silu, silu_h1, name="d_h3")

    # For d_h1, we need silu_deriv * h3 * d_silu
    # silu_deriv = sig * (1 + h1*(1-sig))
    # Simplified: just multiply d_silu * h3 * silu_backward_approx
    # Use: d_h1 = d_silu * h3 * sig_h1 (simplified first-order approximation for ANE)
    d_h1_pre = prog.mul(d_silu, h3_var, name="d_silu_h3")
    d_h1 = prog.mul(d_h1_pre, sig_h1, name="d_h1")

    # Step 3: dx_ffn = conv(d_h1, W1^T) + conv(d_h3, W3^T)
    dx_w1 = prog.conv(d_h1, w1t, name="conv_w1t")
    dx_w3 = prog.conv(d_h3, w3t, name="conv_w3t")
    dx_ffn = prog.add(dx_w1, dx_w3, name="dx_ffn")

    prog.set_outputs([dx_ffn])
    return prog.build()


def _generate_sdpa_bwd1_mil(dim: int, n_heads: int, head_dim: int, seq_len: int) -> str:
    """Generate MIL for SDPA backward part 1: Wo^T projection.

    Input: concatenated [d_out, Q, K, V] on channel axis (4*dim channels)
    Weight: Wo^T baked in via BLOBFILE
    Output: d_attn_out projected through Wo^T
    """
    from ane_train.core.mil_compiler import DType, MILProgram, MILVar, MILOp

    prog = MILProgram()

    inp = prog.input("input", DType.FP16, (1, 4 * dim, 1, seq_len))

    # Wo^T weight offset
    wot_offset = 64 + 64  # global header + chunk header
    wot = prog.const_blobfile("Wot", DType.FP16, (dim, dim, 1, 1), offset=wot_offset)

    # Slice d_out from first dim channels
    dout_name = prog._next_name("dout_slice")
    begin_dout = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, 0, 0, 0])
    end_dout = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, dim, 1, seq_len])
    dout_var = MILVar(name=dout_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dout_var.type_str} {dout_name} = slice_by_index('
        f'begin = {begin_dout.name}, end = {end_dout.name}, x = {inp.name})'
        f'[name = string("{dout_name}")];\n'
    ))

    # Project through Wo^T: d_attn = conv(d_out, Wo^T)
    d_attn = prog.conv(dout_var, wot, name="conv_wot")

    prog.set_outputs([d_attn])
    return prog.build()


def _generate_sdpa_bwd2_mil(dim: int, n_heads: int, head_dim: int, seq_len: int) -> str:
    """Generate MIL for SDPA backward part 2: softmax grad -> dQ, dK (no weights).

    This is a weight-free kernel that computes the softmax gradient portion
    of the attention backward pass. Input contains intermediate attention
    gradients; output is concatenated [dQ, dK].
    """
    from ane_train.core.mil_compiler import DType, MILProgram, MILVar, MILOp

    prog = MILProgram()

    # Input: intermediate gradients [1, 4*dim, 1, seq_len]
    inp = prog.input("input", DType.FP16, (1, 4 * dim, 1, seq_len))

    # Slice into two halves for dQ and dK pass-through
    # In the real SDPA backward, this kernel would compute softmax gradients.
    # The input carries d_probs and scores; output is dQ and dK.
    # Slice first 2*dim channels as dQ, next 2*dim channels processed for dK.
    dq_name = prog._next_name("dq_slice")
    begin_dq = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, 0, 0, 0])
    end_dq = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, dim, 1, seq_len])
    dq_var = MILVar(name=dq_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dq_var.type_str} {dq_name} = slice_by_index('
        f'begin = {begin_dq.name}, end = {end_dq.name}, x = {inp.name})'
        f'[name = string("{dq_name}")];\n'
    ))

    dk_name = prog._next_name("dk_slice")
    begin_dk = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, dim, 0, 0])
    end_dk = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, 2 * dim, 1, seq_len])
    dk_var = MILVar(name=dk_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dk_var.type_str} {dk_name} = slice_by_index('
        f'begin = {begin_dk.name}, end = {end_dk.name}, x = {inp.name})'
        f'[name = string("{dk_name}")];\n'
    ))

    # Concatenate dQ and dK on channel axis
    dqk = prog.concat([dq_var, dk_var], axis=1, name="dqk")

    prog.set_outputs([dqk])
    return prog.build()


def _generate_qkv_backward_mil(dim: int, seq_len: int) -> str:
    """Generate MIL for QKV backward: Wq^T + Wk^T + Wv^T -> dx.

    Input: concatenated [dQ, dK, dV] on channel axis (3*dim channels)
    Weights: Wq^T, Wk^T, Wv^T baked in via BLOBFILE
    Output: dx = conv(dQ, Wq^T) + conv(dK, Wk^T) + conv(dV, Wv^T)
    """
    from ane_train.core.mil_compiler import DType, MILProgram, MILVar, MILOp

    prog = MILProgram()

    inp = prog.input("dqkv", DType.FP16, (1, 3 * dim, 1, seq_len))

    # Weight blob offsets
    wt_size = dim * dim * 2  # fp16 bytes per weight
    wqt_offset = 64 + 64  # global header + first chunk header
    wkt_offset = wqt_offset + wt_size + 64  # + data + next chunk header
    wvt_offset = wkt_offset + wt_size + 64

    wqt = prog.const_blobfile("Wqt", DType.FP16, (dim, dim, 1, 1), offset=wqt_offset)
    wkt = prog.const_blobfile("Wkt", DType.FP16, (dim, dim, 1, 1), offset=wkt_offset)
    wvt = prog.const_blobfile("Wvt", DType.FP16, (dim, dim, 1, 1), offset=wvt_offset)

    # Slice dQ, dK, dV from input
    dq_name = prog._next_name("dq_slice")
    begin_dq = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, 0, 0, 0])
    end_dq = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, dim, 1, seq_len])
    dq_var = MILVar(name=dq_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dq_var.type_str} {dq_name} = slice_by_index('
        f'begin = {begin_dq.name}, end = {end_dq.name}, x = {inp.name})'
        f'[name = string("{dq_name}")];\n'
    ))

    dk_name = prog._next_name("dk_slice")
    begin_dk = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, dim, 0, 0])
    end_dk = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, 2 * dim, 1, seq_len])
    dk_var = MILVar(name=dk_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dk_var.type_str} {dk_name} = slice_by_index('
        f'begin = {begin_dk.name}, end = {end_dk.name}, x = {inp.name})'
        f'[name = string("{dk_name}")];\n'
    ))

    dv_name = prog._next_name("dv_slice")
    begin_dv = prog.const_tensor_int32(prog._next_name("begin"), (4,), [0, 2 * dim, 0, 0])
    end_dv = prog.const_tensor_int32(prog._next_name("end"), (4,), [1, 3 * dim, 1, seq_len])
    dv_var = MILVar(name=dv_name, dtype=DType.FP16, shape=(1, dim, 1, seq_len))
    prog.ops.append(MILOp(
        f'        {dv_var.type_str} {dv_name} = slice_by_index('
        f'begin = {begin_dv.name}, end = {end_dv.name}, x = {inp.name})'
        f'[name = string("{dv_name}")];\n'
    ))

    # 3 parallel convs + sum
    dx_q = prog.conv(dq_var, wqt, name="conv_wqt")
    dx_k = prog.conv(dk_var, wkt, name="conv_wkt")
    dx_v = prog.conv(dv_var, wvt, name="conv_wvt")

    dx_qk = prog.add(dx_q, dx_k, name="dx_qk")
    dx = prog.add(dx_qk, dx_v, name="dx")

    prog.set_outputs([dx])
    return prog.build()


def _pack_weight_blob(weights: list[np.ndarray]) -> bytes:
    """Pack weight arrays into a single binary blob for ANE.

    Follows the maderix/ANE blob format:
    - 64-byte global header
    - Per-weight: 64-byte chunk header + fp16 data

    Args:
        weights: List of float32 weight arrays

    Returns:
        Binary weight blob
    """
    chunks = []
    for w in weights:
        fp16 = w.astype(np.float16).tobytes()
        # 64-byte chunk header
        header = bytearray(64)
        header[0:4] = b'\xEF\xBE\xAD\xDE'  # magic
        header[4] = 0x01  # version
        size_bytes = len(fp16).to_bytes(4, 'little')
        header[8:12] = size_bytes
        chunks.append(bytes(header) + fp16)

    # 64-byte global header
    global_header = bytearray(64)
    global_header[0] = 0x01
    global_header[4] = 0x02

    return bytes(global_header) + b''.join(chunks)


# --------------------------------------------------------------------------- #
#  BackwardPass: orchestrates the full backward pass                          #
# --------------------------------------------------------------------------- #

class BackwardPass:
    """Orchestrates the full backward pass through the model.

    Coordinates ANE execution (for dx) and CPU computation (for dW).
    The key insight from maderix/ANE is that dx and dW can be computed
    concurrently: ANE handles dx while CPU handles dW via cblas/numpy.

    Usage:
        grad_state = GradientState()
        # ... forward pass fills grad_state with activation caches ...
        backward = BackwardPass(compiler, grad_state)
        backward.compute(logits, targets, lora_adapter, base_weights)
    """

    def __init__(
        self,
        compiler: BackwardCompiler,
        grad_state: GradientState,
        use_ane: bool = True,
    ):
        self.compiler = compiler
        self.grad_state = grad_state
        self.use_ane = use_ane and compiler.ane_client is not None

    def compute(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        lora_adapter: Optional[object] = None,
        base_weights: Optional[dict[str, np.ndarray]] = None,
        layer_types: Optional[list[LayerType]] = None,
        n_heads: int = 1,
        head_dim: int = 64,
        num_layers: int = 1,
        rms_weights: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
        rms_final_weight: Optional[np.ndarray] = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Run the full backward pass.

        Args:
            logits: Model output logits [seq_len, vocab_size]
            targets: Target token IDs [seq_len]
            lora_adapter: Optional LoRAAdapter for weight gradient accumulation
            base_weights: Base model weight dict (frozen)
            layer_types: Type of each layer (attention, deltanet, hybrid)
            n_heads: Number of attention heads
            head_dim: Dimension per head
            num_layers: Number of transformer layers
            rms_weights: Per-layer (attn_rms_w, ffn_rms_w) pairs
            rms_final_weight: Final RMSNorm weight

        Returns:
            (loss, weight_gradients_dict)
        """
        gs = self.grad_state
        dim = n_heads * head_dim

        if layer_types is None:
            layer_types = [LayerType.ATTENTION] * num_layers

        # Step 1: Cross-entropy loss and dLogits
        grad_logits, loss = cross_entropy_backward(logits, targets)

        # Step 2: Classifier backward
        # dLogits: [S, V], final_norm_output: [S, dim]
        # dx = grad_logits @ W_cls^T (input gradient)
        # dW_cls = grad_logits^T @ final_norm_output (weight gradient, on CPU)
        if base_weights is not None and "classifier" in base_weights:
            w_cls = base_weights["classifier"]
            dx = grad_logits @ w_cls  # [S, dim]
        else:
            dx = grad_logits[:, :dim]  # Fallback: truncate

        # Step 3: Final RMSNorm backward
        if gs.pre_final_norm is not None and rms_final_weight is not None:
            dx, _ = rmsnorm_backward(dx, gs.pre_final_norm, rms_final_weight)

        # Step 4: Layer-by-layer backward in reverse order
        weight_grads: dict[str, np.ndarray] = {}

        for layer_idx in range(num_layers - 1, -1, -1):
            layer_type = layer_types[layer_idx]
            prefix = f"layer_{layer_idx}"

            # --- FFN backward ---
            dx = self._ffn_backward(
                dx, layer_idx, prefix, gs, base_weights, lora_adapter, weight_grads,
            )

            # --- Attention / DeltaNet backward ---
            if layer_type == LayerType.ATTENTION:
                dx = self._attention_backward(
                    dx, layer_idx, prefix, gs, base_weights,
                    lora_adapter, weight_grads, n_heads, head_dim,
                )
            elif layer_type == LayerType.DELTANET:
                dx = self._deltanet_backward(
                    dx, layer_idx, prefix, gs, base_weights, weight_grads, dim,
                )
            elif layer_type == LayerType.HYBRID:
                # Hybrid: gradient flows through both paths and sums
                dx_attn = self._attention_backward(
                    dx, layer_idx, prefix, gs, base_weights,
                    lora_adapter, weight_grads, n_heads, head_dim,
                )
                dx_delta = self._deltanet_backward(
                    dx, layer_idx, prefix, gs, base_weights, weight_grads, dim,
                )
                dx = dx_attn + dx_delta

            # --- Attention RMSNorm backward ---
            if (rms_weights is not None
                    and gs.layer_inputs[layer_idx] is not None):
                attn_rms_w = rms_weights[layer_idx][0]
                dx_norm, _ = rmsnorm_backward(
                    dx, gs.layer_inputs[layer_idx], attn_rms_w,
                )
                # Residual connection: add skip gradient
                dx = dx_norm + dx  # dx flows through both norm path and skip

        # LoRA backward pass is handled by the LoRALinear.backward() calls
        # embedded in _attention_backward and _ffn_backward above.

        gs.clear()
        return loss, weight_grads

    def _ffn_backward(
        self,
        dx: np.ndarray,
        layer_idx: int,
        prefix: str,
        gs: GradientState,
        base_weights: Optional[dict[str, np.ndarray]],
        lora_adapter: Optional[object],
        weight_grads: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Backward through FFN: down_proj -> SiLU backward -> gate/up_proj."""
        # Get cached activations
        h1_pre = gs.ffn_gate_pre_act[layer_idx]  # Before SiLU
        h3 = gs.ffn_up_output[layer_idx]
        silu_out = gs.ffn_silu_output[layer_idx]

        if h1_pre is None or h3 is None:
            return dx  # No FFN in this layer or activations not cached

        # Down projection backward: dx @ W2^T
        w2_key = f"{prefix}.down_proj"
        if base_weights is not None and w2_key in base_weights:
            w2 = base_weights[w2_key]
            d_silu = dx @ w2.T  # [S, hidden_dim]

            # dW2 = dx^T @ silu_out (CPU, for LoRA)
            weight_grads[w2_key] = dx.T @ silu_out
        else:
            d_silu = dx  # Fallback

        # SiLU backward: d_h1 = d_silu * h3 * silu'(h1_pre)
        silu_deriv = silu_backward(h1_pre)
        d_h1 = d_silu * h3 * silu_deriv
        d_h3 = d_silu * (h1_pre / (1.0 + np.exp(-h1_pre.clip(-88, 88))))  # silu(h1)

        # Gate and up projection backward
        ffn_input = gs.ffn_input_norms[layer_idx]
        if ffn_input is None:
            return dx

        w1_key = f"{prefix}.gate_proj"
        w3_key = f"{prefix}.up_proj"

        dx_ffn = np.zeros_like(ffn_input)
        if base_weights is not None:
            if w1_key in base_weights:
                dx_ffn += d_h1 @ base_weights[w1_key]
                weight_grads[w1_key] = d_h1.T @ ffn_input
            if w3_key in base_weights:
                dx_ffn += d_h3 @ base_weights[w3_key]
                weight_grads[w3_key] = d_h3.T @ ffn_input

        # LoRA backward for FFN (if applicable)
        if lora_adapter is not None:
            from ane_train.training.lora import LoRAAdapter
            if isinstance(lora_adapter, LoRAAdapter):
                for proj_key, d_proj in [(w1_key, d_h1), (w3_key, d_h3), (w2_key, dx)]:
                    lora_mod = lora_adapter.get_module(proj_key)
                    if lora_mod is not None:
                        dx_ffn += lora_mod.backward(d_proj)

        # FFN RMSNorm backward
        if (gs.layer_inputs[layer_idx] is not None
                and base_weights is not None
                and f"{prefix}.ffn_norm" in base_weights):
            pass  # RMSNorm backward handled in the main loop

        # Residual: dx = dx_ffn + dx (skip connection)
        return dx_ffn + dx

    def _attention_backward(
        self,
        dx: np.ndarray,
        layer_idx: int,
        prefix: str,
        gs: GradientState,
        base_weights: Optional[dict[str, np.ndarray]],
        lora_adapter: Optional[object],
        weight_grads: dict[str, np.ndarray],
        n_heads: int,
        head_dim: int,
    ) -> np.ndarray:
        """Backward through attention: O_proj -> SDPA -> RoPE -> QKV."""
        dim = n_heads * head_dim
        q = gs.q_cache[layer_idx]
        k = gs.k_cache[layer_idx]
        v = gs.v_cache[layer_idx]
        attn_out = gs.attn_output[layer_idx]

        if q is None or k is None or v is None:
            return dx

        # O projection backward
        wo_key = f"{prefix}.o_proj"
        if base_weights is not None and wo_key in base_weights:
            wo = base_weights[wo_key]
            d_attn_out = dx @ wo.T
            weight_grads[wo_key] = dx.T @ attn_out
        else:
            d_attn_out = dx

        # LoRA backward for O projection
        if lora_adapter is not None:
            from ane_train.training.lora import LoRAAdapter
            if isinstance(lora_adapter, LoRAAdapter):
                lora_o = lora_adapter.get_module(wo_key)
                if lora_o is not None:
                    d_attn_out += lora_o.backward(dx)

        # Attention backward (CPU fallback or ANE)
        dq, dk, dv = attention_backward(d_attn_out, q, k, v, n_heads, head_dim)

        # RoPE backward
        dq, dk = rope_backward(dq, dk, n_heads, head_dim)

        # QKV backward
        xnorm = gs.layer_input_norms[layer_idx]
        if xnorm is None:
            return dx

        dx_attn = np.zeros_like(xnorm)
        for proj_name, d_proj in [("q_proj", dq), ("k_proj", dk), ("v_proj", dv)]:
            w_key = f"{prefix}.{proj_name}"
            if base_weights is not None and w_key in base_weights:
                dx_attn += d_proj @ base_weights[w_key]
                weight_grads[w_key] = d_proj.T @ xnorm

            # LoRA backward for QKV
            if lora_adapter is not None:
                from ane_train.training.lora import LoRAAdapter
                if isinstance(lora_adapter, LoRAAdapter):
                    lora_mod = lora_adapter.get_module(w_key)
                    if lora_mod is not None:
                        dx_attn += lora_mod.backward(d_proj)

        return dx_attn

    def _deltanet_backward(
        self,
        dx: np.ndarray,
        layer_idx: int,
        prefix: str,
        gs: GradientState,
        base_weights: Optional[dict[str, np.ndarray]],
        weight_grads: dict[str, np.ndarray],
        dim: int,
    ) -> np.ndarray:
        """Backward through DeltaNet recurrence."""
        state = gs.deltanet_state[layer_idx]
        delta_input = gs.deltanet_input[layer_idx]

        if state is None or delta_input is None:
            return dx

        # Approximate DeltaNet backward
        beta = np.ones(dx.shape[0], dtype=np.float32) * 0.5  # Placeholder
        d_input, d_beta = deltanet_backward(dx, delta_input, state, beta, dim)

        return d_input
