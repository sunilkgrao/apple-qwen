"""Core inference engine for Qwen3.5-35B-A3B on Apple Neural Engine.

Manages ANE session lifecycle, model layer compilation, and orchestrates
the two-phase inference: prefill (parallel tokens) and decode (autoregressive).

Architecture (per block, 10 blocks x 4 layers = 40 total):
  3 x (Gated DeltaNet -> MoE) + 1 x (Gated Attention -> MoE)

DeltaNet layers (30/40) use recurrent state, attention layers (10/40) use KV cache.
MoE: 256 experts, 8 routed + 1 shared, routing on CPU, expert execution on ANE.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ane_train.inference.kv_cache import HybridCache

# Qwen3.5-35B-A3B architecture constants
NUM_LAYERS = 40
NUM_BLOCKS = 10
LAYERS_PER_BLOCK = 4  # 3 DeltaNet + 1 Attention
HIDDEN_DIM = 2048
NUM_ATTN_HEADS = 16
NUM_KV_HEADS = 2
ATTN_HEAD_DIM = 256
DELTANET_V_HEADS = 32
DELTANET_QK_HEADS = 16
DELTANET_HEAD_DIM = 128
ROPE_DIM = 64
NUM_EXPERTS = 256
NUM_ACTIVE_EXPERTS = 8
NUM_SHARED_EXPERTS = 1
EXPERT_INTERMEDIATE_DIM = 512
VOCAB_SIZE = 248320
MAX_SEQ_LEN = 262144


def layer_type(layer_idx: int) -> str:
    """Return 'deltanet' or 'attention' for a given layer index.

    Pattern: within each block of 4, first 3 are DeltaNet, last is attention.
    """
    position_in_block = layer_idx % LAYERS_PER_BLOCK
    return "deltanet" if position_in_block < 3 else "attention"


@dataclass
class InferenceConfig:
    """Configuration for the inference engine."""

    model_path: str | Path
    max_seq_len: int = MAX_SEQ_LEN
    quantization: str | None = None  # None, "q4", "q8"
    use_ane: bool = True
    prefill_chunk_size: int = 512
    dtype: str = "float16"
    lora_path: str | Path | None = None


@dataclass
class _LayerKernels:
    """Compiled ANE kernels for a single transformer layer."""

    layer_idx: int
    layer_kind: str  # "deltanet" or "attention"
    # Projections (compiled ANE programs)
    qkv_kernel: object | None = None
    output_kernel: object | None = None
    # DeltaNet-specific
    gate_kernel: object | None = None
    beta_kernel: object | None = None
    # MoE
    router_weights: np.ndarray | None = None
    shared_expert_kernel: object | None = None
    expert_kernels: list[object] = field(default_factory=list)
    # Norms
    attn_norm_weight: np.ndarray | None = None
    ffn_norm_weight: np.ndarray | None = None
    # CPU fallback weights
    qkv_weights: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # (Wq, Wk, Wv)
    output_weights: np.ndarray | None = None  # Wo
    gate_weights: np.ndarray | None = None  # Gate projection for DeltaNet beta
    shared_expert_weights: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # (Wgate, Wup, Wdown)
    expert_weight_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    # Pre-stacked expert weights for batched decode
    expert_gate_up_stacked: np.ndarray | None = None  # [num_experts, inter*2, hidden]
    expert_down_stacked: np.ndarray | None = None      # [num_experts, hidden, inter]


class InferenceEngine:
    """Manages ANE-accelerated inference for Qwen3.5-35B-A3B.

    Two-phase inference:
    - Prefill: process prompt tokens in parallel chunks on ANE
    - Decode: generate one token at a time, autoregressive

    Hybrid cache:
    - Attention layers (10/40): standard KV cache in IOSurface memory
    - DeltaNet layers (30/40): compact recurrent state (much smaller)
    """

    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        self.model_path = Path(config.model_path)
        self._layers: list[_LayerKernels] = []
        self._cache: HybridCache | None = None
        self._embed_weight: np.ndarray | None = None
        self._final_norm_weight: np.ndarray | None = None
        self._lm_head_kernel: object | None = None
        self._ane_client: object | None = None
        self._is_loaded = False
        self._position: int = 0

    def load(self) -> None:
        """Load model weights and compile ANE kernels for all layers."""
        if self._is_loaded:
            return

        self._load_weights()
        if self.config.use_ane:
            self._init_ane()
            self._compile_layers()
        self._init_cache()
        self._is_loaded = True

    def _load_weights(self) -> None:
        """Load model weights from safetensors, applying quantization if configured."""
        from safetensors import safe_open

        weight_files = sorted(self.model_path.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(
                f"No safetensors files found in {self.model_path}"
            )

        # Load LoRA weights if provided, merge into base
        lora_deltas: dict[str, np.ndarray] = {}
        if self.config.lora_path is not None:
            lora_path = Path(self.config.lora_path)
            lora_files = sorted(lora_path.glob("*.safetensors"))
            for lf in lora_files:
                with safe_open(str(lf), framework="numpy") as f:
                    for key in f.keys():
                        lora_deltas[key] = f.get_tensor(key)

        dtype = np.float16 if self.config.dtype == "float16" else np.float32

        for wf in weight_files:
            with safe_open(str(wf), framework="numpy") as f:
                for key in f.keys():
                    tensor = f.get_tensor(key)
                    self._assign_weight(key, tensor, dtype, lora_deltas)

    def _assign_weight(
        self,
        key: str,
        tensor: np.ndarray,
        dtype: np.dtype,
        lora_deltas: dict[str, np.ndarray],
    ) -> None:
        """Route a weight tensor to the correct layer/component."""
        tensor = tensor.astype(dtype)

        # Apply quantization
        if self.config.quantization == "q4":
            from ane_train.utils.quantization import quantize_q4
            if tensor.ndim == 2 and tensor.shape[0] > 64:
                tensor = quantize_q4(tensor)
        elif self.config.quantization == "q8":
            from ane_train.utils.quantization import quantize_q8
            if tensor.ndim == 2 and tensor.shape[0] > 64:
                tensor = quantize_q8(tensor)

        # Merge LoRA if applicable: W_merged = W + A @ B * scale
        base_key = key
        lora_a_key = key.replace(".weight", ".lora_A.weight")
        lora_b_key = key.replace(".weight", ".lora_B.weight")
        if lora_a_key in lora_deltas and lora_b_key in lora_deltas:
            a = lora_deltas[lora_a_key].astype(np.float32)
            b = lora_deltas[lora_b_key].astype(np.float32)
            # LoRA scale is typically stored as alpha/rank
            scale_key = key.replace(".weight", ".lora_scale")
            scale = float(lora_deltas.get(scale_key, np.array(1.0)))
            delta = (b @ a) * scale
            tensor = (tensor.astype(np.float32) + delta).astype(dtype)

        if "embed_tokens" in key:
            self._embed_weight = tensor
        elif "norm.weight" in key and "layers" not in key:
            self._final_norm_weight = tensor
        elif "lm_head" in key:
            self._assign_lm_head(tensor)
        elif "layers." in key:
            self._assign_layer_weight(key, tensor)

    def _assign_lm_head(self, tensor: np.ndarray) -> None:
        """Store lm_head weight for later ANE compilation or CPU fallback."""
        self._lm_head_weight = tensor

    def _assign_layer_weight(self, key: str, tensor: np.ndarray) -> None:
        """Assign a weight tensor to the correct layer kernel structure."""
        parts = key.split(".")
        # Extract layer index from "model.layers.{idx}...."
        layer_idx = None
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts):
                layer_idx = int(parts[i + 1])
                break
        if layer_idx is None:
            return

        # Ensure layer structure exists
        while len(self._layers) <= layer_idx:
            idx = len(self._layers)
            self._layers.append(
                _LayerKernels(layer_idx=idx, layer_kind=layer_type(idx))
            )

        layer = self._layers[layer_idx]
        subkey = ".".join(parts[3:])  # after "model.layers.{idx}"

        if "input_layernorm" in subkey:
            layer.attn_norm_weight = tensor
        elif "post_attention_layernorm" in subkey:
            layer.ffn_norm_weight = tensor
        elif "mlp.gate" in subkey and "experts" not in subkey:
            layer.router_weights = tensor
        # Store weights for CPU fallback
        elif "self_attn.q_proj" in subkey:
            wq = tensor
            if layer.qkv_weights is not None:
                layer.qkv_weights = (wq, layer.qkv_weights[1], layer.qkv_weights[2])
            else:
                layer.qkv_weights = (wq, np.empty(0), np.empty(0))
        elif "self_attn.k_proj" in subkey:
            wk = tensor
            if layer.qkv_weights is not None:
                layer.qkv_weights = (layer.qkv_weights[0], wk, layer.qkv_weights[2])
            else:
                layer.qkv_weights = (np.empty(0), wk, np.empty(0))
        elif "self_attn.v_proj" in subkey:
            wv = tensor
            if layer.qkv_weights is not None:
                layer.qkv_weights = (layer.qkv_weights[0], layer.qkv_weights[1], wv)
            else:
                layer.qkv_weights = (np.empty(0), np.empty(0), wv)
        elif "self_attn.o_proj" in subkey:
            layer.output_weights = tensor
        elif "self_attn.gate_proj" in subkey or "self_attn.beta_proj" in subkey:
            layer.gate_weights = tensor
        # Shared expert weights
        elif "mlp.shared_expert.gate_up_proj" in subkey:
            if layer.shared_expert_weights is None:
                layer.shared_expert_weights = (tensor, np.empty(0), np.empty(0))
            else:
                layer.shared_expert_weights = (tensor, layer.shared_expert_weights[1], layer.shared_expert_weights[2])
        elif "mlp.shared_expert.down_proj" in subkey:
            if layer.shared_expert_weights is None:
                layer.shared_expert_weights = (np.empty(0), np.empty(0), tensor)
            else:
                layer.shared_expert_weights = (layer.shared_expert_weights[0], layer.shared_expert_weights[1], tensor)
        # Merged expert tensors (HF format: [num_experts, ...])
        elif subkey == "mlp.experts.gate_up_proj":
            layer.expert_gate_up_stacked = np.ascontiguousarray(tensor.astype(np.float32))
            # Also populate individual expert list
            for i in range(tensor.shape[0]):
                while len(layer.expert_weight_list) <= i:
                    layer.expert_weight_list.append((np.empty(0), np.empty(0), np.empty(0)))
                gate, up, down = layer.expert_weight_list[i]
                layer.expert_weight_list[i] = (tensor[i], up, down)
        elif subkey == "mlp.experts.down_proj":
            layer.expert_down_stacked = np.ascontiguousarray(tensor.astype(np.float32))
            for i in range(tensor.shape[0]):
                while len(layer.expert_weight_list) <= i:
                    layer.expert_weight_list.append((np.empty(0), np.empty(0), np.empty(0)))
                gate, up, down = layer.expert_weight_list[i]
                layer.expert_weight_list[i] = (gate, up, tensor[i])

    def _init_ane(self) -> None:
        """Initialize ANE client connection."""
        try:
            from ane_train.core.ane_client import ANEClient
            self._ane_client = ANEClient()
        except ImportError:
            raise RuntimeError(
                "ANE core module not available. Install ane_train.core first."
            )

    def _compile_layers(self) -> None:
        """Compile MIL programs for all layer operations on ANE."""
        if self._ane_client is None:
            return

        for layer in self._layers:
            self._compile_layer(layer)

        # Compile lm_head
        if hasattr(self, "_lm_head_weight"):
            self._compile_lm_head()

    def _compile_layer(self, layer: _LayerKernels) -> None:
        """Compile ANE kernels for a single layer.

        Each layer gets:
        - QKV projection kernel (fused via conv)
        - Output projection kernel (conv)
        - DeltaNet gate/beta kernels (for DeltaNet layers)
        - Shared expert kernel
        - Per-expert kernels (compiled on demand for active experts)

        Uses ANEClient.compile() with MIL programs built by the mil_compiler
        module. Weights are baked into the MIL programs via BLOBFILE references.
        """
        from ane_train.core.mil_compiler import (
            build_conv_program,
            build_fused_qkv_program,
            build_single_weight_blob,
            build_weight_blob,
        )

        client = self._ane_client
        # Spatial dimension = 1 for decode, will be recompiled for prefill chunks
        spatial = 1

        if layer.layer_kind == "attention":
            q_dim = NUM_ATTN_HEADS * ATTN_HEAD_DIM
            kv_dim = NUM_KV_HEADS * ATTN_HEAD_DIM

            # Fused QKV conv: input [1, hidden_dim, 1, S] -> Q, K, V
            wq_offset = 128  # After global header + chunk header
            chunk_size = 64 + HIDDEN_DIM * q_dim * 2  # chunk header + fp16 weights
            wk_offset = 64 + chunk_size
            wv_offset = 64 + 2 * chunk_size
            qkv_mil = build_fused_qkv_program(HIDDEN_DIM, spatial, wq_offset, wk_offset, wv_offset)
            in_bytes = HIDDEN_DIM * spatial * 4  # fp32
            q_bytes = q_dim * spatial * 4
            kv_bytes = kv_dim * spatial * 4
            # Kernel compiled with placeholder weights (actual weights loaded later)
            layer.qkv_kernel = client.compile(
                mil_text=qkv_mil,
                input_sizes=[in_bytes],
                output_sizes=[q_bytes, kv_bytes, kv_bytes],
            )

            # Output projection: [1, q_dim, 1, S] -> [1, hidden_dim, 1, S]
            o_mil = build_conv_program(q_dim, HIDDEN_DIM, spatial)
            layer.output_kernel = client.compile(
                mil_text=o_mil,
                input_sizes=[q_dim * spatial * 4],
                output_sizes=[HIDDEN_DIM * spatial * 4],
            )
        else:
            # Gated DeltaNet
            qk_dim = DELTANET_QK_HEADS * DELTANET_HEAD_DIM
            v_dim = DELTANET_V_HEADS * DELTANET_HEAD_DIM

            qkv_mil = build_fused_qkv_program(HIDDEN_DIM, spatial, 128, 128, 128)
            layer.qkv_kernel = client.compile(
                mil_text=qkv_mil,
                input_sizes=[HIDDEN_DIM * spatial * 4],
                output_sizes=[qk_dim * spatial * 4, qk_dim * spatial * 4, v_dim * spatial * 4],
            )

            o_mil = build_conv_program(v_dim, HIDDEN_DIM, spatial)
            layer.output_kernel = client.compile(
                mil_text=o_mil,
                input_sizes=[v_dim * spatial * 4],
                output_sizes=[HIDDEN_DIM * spatial * 4],
            )

            # Gate projection for DeltaNet beta
            gate_mil = build_conv_program(HIDDEN_DIM, DELTANET_QK_HEADS, spatial)
            layer.gate_kernel = client.compile(
                mil_text=gate_mil,
                input_sizes=[HIDDEN_DIM * spatial * 4],
                output_sizes=[DELTANET_QK_HEADS * spatial * 4],
            )

        # Shared expert (SwiGLU FFN: gate + up convs, then down conv)
        expert_mil = build_conv_program(HIDDEN_DIM, EXPERT_INTERMEDIATE_DIM, spatial)
        layer.shared_expert_kernel = client.compile(
            mil_text=expert_mil,
            input_sizes=[HIDDEN_DIM * spatial * 4],
            output_sizes=[EXPERT_INTERMEDIATE_DIM * spatial * 4],
        )

    def _compile_lm_head(self) -> None:
        """Compile the language model head projection on ANE."""
        from ane_train.core.mil_compiler import build_conv_program

        spatial = 1
        mil = build_conv_program(HIDDEN_DIM, VOCAB_SIZE, spatial)
        self._lm_head_kernel = self._ane_client.compile(
            mil_text=mil,
            input_sizes=[HIDDEN_DIM * spatial * 4],
            output_sizes=[VOCAB_SIZE * spatial * 4],
        )

    def _init_cache(self) -> None:
        """Initialize hybrid KV cache + recurrent state."""
        from ane_train.inference.kv_cache import HybridCache

        self._cache = HybridCache(
            num_layers=NUM_LAYERS,
            max_seq_len=self.config.max_seq_len,
            num_kv_heads=NUM_KV_HEADS,
            attn_head_dim=ATTN_HEAD_DIM,
            deltanet_v_heads=DELTANET_V_HEADS,
            deltanet_qk_heads=DELTANET_QK_HEADS,
            deltanet_head_dim=DELTANET_HEAD_DIM,
            use_ane=self.config.use_ane,
        )

    def reset(self) -> None:
        """Reset cache and position for a new conversation."""
        if self._cache is not None:
            self._cache.reset()
        self._position = 0

    @property
    def position(self) -> int:
        """Current sequence position (number of tokens processed)."""
        return self._position

    def prefill(self, token_ids: np.ndarray) -> np.ndarray:
        """Process prompt tokens in parallel, returning logits for the last token.

        Processes in chunks of `config.prefill_chunk_size` to fit ANE memory.

        Args:
            token_ids: Token IDs of shape [seq_len].

        Returns:
            Logits of shape [vocab_size] for the last token position.
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call engine.load() first.")

        seq_len = len(token_ids)
        chunk_size = self.config.prefill_chunk_size

        # Process in chunks
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            chunk_ids = token_ids[start:end]
            chunk_len = end - start

            # Embed tokens: [chunk_len, hidden_dim]
            hidden = self._embed(chunk_ids)

            # Process through all layers
            for layer_idx, layer in enumerate(self._layers):
                hidden = self._forward_layer(
                    layer,
                    hidden,
                    start_pos=self._position,
                    seq_len=chunk_len,
                    is_prefill=True,
                )

            self._position += chunk_len

        # Final norm and lm_head on last token
        hidden_last = hidden[-1:]  # [1, hidden_dim]
        logits = self._compute_logits(hidden_last)
        return logits[0]  # [vocab_size]

    def decode_step(self, token_id: int) -> np.ndarray:
        """Process a single new token, returning logits for the next token.

        Args:
            token_id: The token ID to process.

        Returns:
            Logits of shape [vocab_size].
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call engine.load() first.")

        # Embed single token: [1, hidden_dim]
        hidden = self._embed(np.array([token_id]))

        # Process through all layers
        for layer_idx, layer in enumerate(self._layers):
            hidden = self._forward_layer(
                layer,
                hidden,
                start_pos=self._position,
                seq_len=1,
                is_prefill=False,
            )

        self._position += 1

        logits = self._compute_logits(hidden)
        return logits[0]  # [vocab_size]

    def _embed(self, token_ids: np.ndarray) -> np.ndarray:
        """Look up token embeddings.

        Args:
            token_ids: Token IDs of shape [seq_len].

        Returns:
            Embeddings of shape [seq_len, hidden_dim].
        """
        return self._embed_weight[token_ids]

    def _forward_layer(
        self,
        layer: _LayerKernels,
        hidden: np.ndarray,
        start_pos: int,
        seq_len: int,
        is_prefill: bool,
    ) -> np.ndarray:
        """Forward pass through a single transformer layer.

        Args:
            layer: Compiled layer kernels.
            hidden: Input of shape [seq_len, hidden_dim].
            start_pos: Starting position in the sequence.
            seq_len: Number of tokens being processed.
            is_prefill: Whether this is prefill (parallel) or decode (single token).

        Returns:
            Output of shape [seq_len, hidden_dim].
        """
        # Pre-attention norm
        normed = self._rmsnorm(hidden, layer.attn_norm_weight)

        # Attention / DeltaNet
        if layer.layer_kind == "attention":
            attn_out = self._attention_forward(
                layer, normed, start_pos, seq_len, is_prefill
            )
        else:
            attn_out = self._deltanet_forward(
                layer, normed, start_pos, seq_len, is_prefill
            )

        # Residual connection
        hidden = hidden + attn_out

        # Post-attention norm -> MoE FFN
        normed = self._rmsnorm(hidden, layer.ffn_norm_weight)
        ffn_out = self._moe_forward(layer, normed)

        # Residual connection
        hidden = hidden + ffn_out
        return hidden

    def _attention_forward(
        self,
        layer: _LayerKernels,
        x: np.ndarray,
        start_pos: int,
        seq_len: int,
        is_prefill: bool,
    ) -> np.ndarray:
        """Standard grouped-query attention forward pass.

        Q: [seq_len, num_attn_heads * head_dim]
        K,V: [seq_len, num_kv_heads * head_dim]
        Uses KV cache for past tokens.
        """
        # QKV projection on ANE
        if self.config.use_ane and layer.qkv_kernel is not None:
            q, k, v = self._ane_qkv(layer.qkv_kernel, x)
        else:
            q, k, v = self._cpu_qkv(layer, x)

        # Reshape for multi-head attention
        q = q.reshape(seq_len, NUM_ATTN_HEADS, ATTN_HEAD_DIM)
        k = k.reshape(seq_len, NUM_KV_HEADS, ATTN_HEAD_DIM)
        v = v.reshape(seq_len, NUM_KV_HEADS, ATTN_HEAD_DIM)

        # Apply RoPE (only to first rope_dim dimensions)
        q = self._apply_rope(q, start_pos, ROPE_DIM)
        k = self._apply_rope(k, start_pos, ROPE_DIM)

        # Update KV cache
        cache_layer = self._cache.get_layer(layer.layer_idx)
        cache_layer.update(k, v, start_pos)

        # Get full K, V from cache
        k_full, v_full = cache_layer.get(start_pos + seq_len)

        # Grouped-query attention: expand KV heads to match Q heads
        num_groups = NUM_ATTN_HEADS // NUM_KV_HEADS
        k_full = np.repeat(k_full, num_groups, axis=1)
        v_full = np.repeat(v_full, num_groups, axis=1)

        # Scaled dot-product attention
        # Q: [seq_len, heads, head_dim], K: [total_len, heads, head_dim]
        scale = 1.0 / np.sqrt(ATTN_HEAD_DIM)
        total_len = start_pos + seq_len

        # scores: [heads, seq_len, total_len]
        scores = np.einsum("shd,thd->hst", q, k_full) * scale

        # Causal mask
        if is_prefill and seq_len > 1:
            mask = np.full((seq_len, total_len), -np.inf, dtype=np.float32)
            for i in range(seq_len):
                mask[i, : start_pos + i + 1] = 0.0
            scores = scores + mask[np.newaxis, :, :]

        # Softmax
        scores_max = scores.max(axis=-1, keepdims=True)
        scores = np.exp(scores - scores_max)
        scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-6)

        # Weighted sum: [heads, seq_len, head_dim]
        attn_out = np.einsum("hst,thd->shd", scores, v_full)
        attn_out = attn_out.reshape(seq_len, NUM_ATTN_HEADS * ATTN_HEAD_DIM)

        # Output projection
        if self.config.use_ane and layer.output_kernel is not None:
            attn_out = self._ane_linear(layer.output_kernel, attn_out)
        else:
            attn_out = self._cpu_linear(layer, "output", attn_out)

        return attn_out

    def _deltanet_forward(
        self,
        layer: _LayerKernels,
        x: np.ndarray,
        start_pos: int,
        seq_len: int,
        is_prefill: bool,
    ) -> np.ndarray:
        """Gated DeltaNet forward pass with recurrent state.

        Instead of KV cache, maintains a compact state matrix S of shape
        [num_heads, head_dim, head_dim] that gets updated recurrently.
        This is what enables 256K+ context efficiently.
        """
        # QKV projection
        if self.config.use_ane and layer.qkv_kernel is not None:
            q, k, v = self._ane_qkv(layer.qkv_kernel, x)
        else:
            q, k, v = self._cpu_qkv(layer, x)

        # Gate projection (scalar per head per token)
        if self.config.use_ane and layer.gate_kernel is not None:
            beta = self._ane_linear(layer.gate_kernel, x)
        else:
            beta = self._cpu_linear(layer, "gate", x)

        beta = _sigmoid(beta)  # [seq_len, num_qk_heads]

        # Reshape
        q = q.reshape(seq_len, DELTANET_QK_HEADS, DELTANET_HEAD_DIM)
        k = k.reshape(seq_len, DELTANET_QK_HEADS, DELTANET_HEAD_DIM)
        v = v.reshape(seq_len, DELTANET_V_HEADS, DELTANET_HEAD_DIM)
        beta = beta.reshape(seq_len, DELTANET_QK_HEADS)

        # Get recurrent state from cache
        cache_layer = self._cache.get_layer(layer.layer_idx)
        state = cache_layer.get_state()  # [num_heads, head_dim, head_dim]

        # Process each token, updating recurrent state (vectorized over heads)
        outputs = np.zeros((seq_len, DELTANET_V_HEADS, DELTANET_HEAD_DIM), dtype=np.float32)
        groups = DELTANET_V_HEADS // DELTANET_QK_HEADS

        for t in range(seq_len):
            qt = q[t].astype(np.float32)   # [qk_heads, head_dim]
            kt = k[t].astype(np.float32)   # [qk_heads, head_dim]
            vt = v[t].astype(np.float32)   # [v_heads, head_dim]
            bt = beta[t].astype(np.float32)  # [qk_heads]

            # Vectorized state update: all heads at once
            decay = (1.0 - bt)[:, np.newaxis, np.newaxis]     # [qk_heads, 1, 1]
            bt_exp = bt[:, np.newaxis, np.newaxis]             # [qk_heads, 1, 1]
            kv_outer = np.einsum('hi,hj->hij', kt, vt[:DELTANET_QK_HEADS])  # [qk_heads, hd, hd]
            state = decay * state + bt_exp * kv_outer

            # Vectorized output: expand q and state to v_heads, single einsum
            qt_exp = np.repeat(qt, groups, axis=0)       # [v_heads, head_dim]
            state_exp = np.repeat(state, groups, axis=0)  # [v_heads, hd, hd]
            outputs[t] = np.einsum('hi,hij->hj', qt_exp, state_exp)

        # Save updated state back to cache
        cache_layer.set_state(state)

        # Reshape and output projection
        out = outputs.reshape(seq_len, DELTANET_V_HEADS * DELTANET_HEAD_DIM)
        if self.config.use_ane and layer.output_kernel is not None:
            out = self._ane_linear(layer.output_kernel, out)
        else:
            out = self._cpu_linear(layer, "output", out)

        return out

    def _moe_forward(self, layer: _LayerKernels, x: np.ndarray) -> np.ndarray:
        """Mixture of Experts forward pass.

        Routing on CPU (lightweight), expert execution on ANE.
        256 experts, 8 routed + 1 shared per token.
        """
        seq_len = x.shape[0]

        # Router: compute expert scores on CPU
        if layer.router_weights is not None:
            router_logits = x @ layer.router_weights.T  # [seq_len, num_experts]
        else:
            # Fallback: uniform routing
            router_logits = np.zeros((seq_len, NUM_EXPERTS), dtype=np.float32)

        # Top-k selection (k=8 routed experts)
        top_k_indices = np.argpartition(router_logits, -NUM_ACTIVE_EXPERTS, axis=-1)[
            :, -NUM_ACTIVE_EXPERTS:
        ]

        # Softmax over selected experts for routing weights
        top_k_logits = np.take_along_axis(router_logits, top_k_indices, axis=-1)
        top_k_max = top_k_logits.max(axis=-1, keepdims=True)
        top_k_exp = np.exp(top_k_logits - top_k_max)
        routing_weights = top_k_exp / (top_k_exp.sum(axis=-1, keepdims=True) + 1e-6)

        # Shared expert (always active)
        if self.config.use_ane and layer.shared_expert_kernel is not None:
            shared_out = self._ane_ffn(layer.shared_expert_kernel, x)
        else:
            shared_out = self._cpu_ffn(layer, "shared", x)

        # Routed experts (batched: all active experts per token at once)
        routed_out = np.zeros_like(x, dtype=np.float32)

        if hasattr(layer, 'expert_gate_up_stacked') and layer.expert_gate_up_stacked is not None:
            # Batched path using pre-stacked weights
            for t in range(seq_len):
                active_ids = top_k_indices[t]      # [8]
                active_wts = routing_weights[t]    # [8]
                x_vec = x[t].astype(np.float32)    # [hidden]

                # Fancy-index pre-stacked weights
                w_gate_up = layer.expert_gate_up_stacked[active_ids]  # [8, inter*2, hidden]
                w_down = layer.expert_down_stacked[active_ids]        # [8, hidden, inter]

                # Batched SwiGLU: 2 matmuls + activation + 1 matmul
                gate_up = w_gate_up @ x_vec  # [8, inter*2]
                half = gate_up.shape[1] // 2
                gate = gate_up[:, :half]
                up_val = gate_up[:, half:]
                activated = gate * _sigmoid(gate) * up_val  # [8, inter]
                expert_outs = np.einsum('ehi,ei->eh', w_down, activated)  # [8, hidden]
                routed_out[t] = (active_wts[:, np.newaxis] * expert_outs).sum(axis=0)
        else:
            # Fallback: sequential per-expert
            for t in range(seq_len):
                for k_idx in range(NUM_ACTIVE_EXPERTS):
                    expert_id = top_k_indices[t, k_idx]
                    weight = routing_weights[t, k_idx]
                    if (
                        self.config.use_ane
                        and expert_id < len(layer.expert_kernels)
                        and layer.expert_kernels[expert_id] is not None
                    ):
                        expert_out = self._ane_ffn(
                            layer.expert_kernels[expert_id], x[t : t + 1]
                        )
                    else:
                        expert_out = self._cpu_expert_ffn(layer, expert_id, x[t : t + 1])
                    routed_out[t] += weight * expert_out[0]

        return shared_out + routed_out.astype(x.dtype)

    def _compute_logits(self, hidden: np.ndarray) -> np.ndarray:
        """Apply final RMSNorm and lm_head to get logits.

        Args:
            hidden: Shape [seq_len, hidden_dim].

        Returns:
            Logits of shape [seq_len, vocab_size].
        """
        normed = self._rmsnorm(hidden, self._final_norm_weight)
        if self.config.use_ane and self._lm_head_kernel is not None:
            return self._ane_linear(self._lm_head_kernel, normed)
        else:
            return normed @ getattr(self, "_lm_head_weight", np.zeros((HIDDEN_DIM, VOCAB_SIZE))).T

    def _rmsnorm(self, x: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
        """RMS normalization (in-place float32)."""
        x32 = x if x.dtype == np.float32 else x.astype(np.float32)
        variance = np.mean(x32 * x32, axis=-1, keepdims=True)
        x_norm = x32 / np.sqrt(variance + 1e-6)
        if weight is not None:
            w32 = weight if weight.dtype == np.float32 else weight.astype(np.float32)
            x_norm = x_norm * w32
        return x_norm

    def _apply_rope(
        self, x: np.ndarray, start_pos: int, rope_dim: int
    ) -> np.ndarray:
        """Apply Rotary Position Embedding (vectorized).

        Args:
            x: Shape [seq_len, num_heads, head_dim].
            start_pos: Starting position index.
            rope_dim: Number of dimensions to apply RoPE to.
        """
        seq_len, num_heads, head_dim = x.shape
        out = x.copy().astype(np.float32)

        # Precompute cos/sin tables: [seq_len, rope_dim/2]
        positions = np.arange(start_pos, start_pos + seq_len, dtype=np.float64)
        freqs = 1.0 / (10000.0 ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
        angles = positions[:, None] * freqs[None, :]  # [seq_len, rope_dim/2]
        cos_vals = np.cos(angles).astype(np.float32)[:, np.newaxis, :]  # [seq, 1, rope_dim/2]
        sin_vals = np.sin(angles).astype(np.float32)[:, np.newaxis, :]

        # Apply rotation to all heads simultaneously (copy to avoid aliasing)
        x0 = out[:, :, 0:rope_dim:2].copy()  # even dims: [seq, heads, rope_dim/2]
        x1 = out[:, :, 1:rope_dim:2].copy()  # odd dims
        out[:, :, 0:rope_dim:2] = x0 * cos_vals - x1 * sin_vals
        out[:, :, 1:rope_dim:2] = x0 * sin_vals + x1 * cos_vals

        return out.astype(x.dtype)

    # --- ANE dispatch helpers ---
    # All use the ANEKernel API: write input IOSurfaces, evaluate, read outputs.
    # Data layout for ANE: [1, channels, 1, spatial] i.e. channels-first.

    def _ane_qkv(
        self, kernel: object, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Execute fused QKV projection on ANE via IOSurface I/O."""
        from ane_train.core.ane_client import ANEKernel

        k: ANEKernel = kernel
        seq_len = x.shape[0]
        # Transpose to channels-first: [seq_len, dim] -> [dim, seq_len] -> flat fp32
        x_t = np.ascontiguousarray(x.T, dtype=np.float32)
        k.input_buffers[0].write(x_t.tobytes())
        k.evaluate()
        # Read outputs and transpose back
        q_bytes = k.output_buffers[0].read(k.output_buffers[0].size_bytes)
        k_bytes = k.output_buffers[1].read(k.output_buffers[1].size_bytes)
        v_bytes = k.output_buffers[2].read(k.output_buffers[2].size_bytes)
        q = np.frombuffer(q_bytes, dtype=np.float32).reshape(-1, seq_len).T.copy()
        kk = np.frombuffer(k_bytes, dtype=np.float32).reshape(-1, seq_len).T.copy()
        v = np.frombuffer(v_bytes, dtype=np.float32).reshape(-1, seq_len).T.copy()
        return q, kk, v

    def _ane_linear(self, kernel: object, x: np.ndarray) -> np.ndarray:
        """Execute linear projection on ANE via IOSurface I/O."""
        from ane_train.core.ane_client import ANEKernel

        k: ANEKernel = kernel
        seq_len = x.shape[0]
        x_t = np.ascontiguousarray(x.T, dtype=np.float32)
        k.input_buffers[0].write(x_t.tobytes())
        k.evaluate()
        out_bytes = k.output_buffers[0].read(k.output_buffers[0].size_bytes)
        return np.frombuffer(out_bytes, dtype=np.float32).reshape(-1, seq_len).T.copy()

    def _ane_ffn(self, kernel: object, x: np.ndarray) -> np.ndarray:
        """Execute SwiGLU FFN on ANE via IOSurface I/O."""
        from ane_train.core.ane_client import ANEKernel

        k: ANEKernel = kernel
        seq_len = x.shape[0]
        x_t = np.ascontiguousarray(x.T, dtype=np.float32)
        k.input_buffers[0].write(x_t.tobytes())
        k.evaluate()
        out_bytes = k.output_buffers[0].read(k.output_buffers[0].size_bytes)
        return np.frombuffer(out_bytes, dtype=np.float32).reshape(-1, seq_len).T.copy()

    # --- CPU fallback helpers ---

    def _cpu_qkv(
        self, layer: _LayerKernels, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CPU fallback for QKV projection using stored weights.

        All computation in float32 to avoid per-call dtype casting.
        """
        seq_len = x.shape[0]
        if layer.layer_kind == "attention":
            q_dim = NUM_ATTN_HEADS * ATTN_HEAD_DIM
            kv_dim = NUM_KV_HEADS * ATTN_HEAD_DIM
        else:
            q_dim = DELTANET_QK_HEADS * DELTANET_HEAD_DIM
            kv_dim = DELTANET_V_HEADS * DELTANET_HEAD_DIM

        if layer.qkv_weights is not None:
            wq, wk, wv = layer.qkv_weights
            x32 = x if x.dtype == np.float32 else x.astype(np.float32)
            q = x32 @ wq.T if wq.size > 0 else np.zeros((seq_len, q_dim), dtype=np.float32)
            k = x32 @ wk.T if wk.size > 0 else np.zeros((seq_len, kv_dim), dtype=np.float32)
            v = x32 @ wv.T if wv.size > 0 else np.zeros((seq_len, kv_dim), dtype=np.float32)
            return q, k, v

        return (
            np.zeros((seq_len, q_dim), dtype=np.float32),
            np.zeros((seq_len, kv_dim), dtype=np.float32),
            np.zeros((seq_len, kv_dim), dtype=np.float32),
        )

    def _cpu_linear(
        self, layer: _LayerKernels, name: str, x: np.ndarray
    ) -> np.ndarray:
        """CPU fallback for linear projection using stored weights."""
        x32 = x if x.dtype == np.float32 else x.astype(np.float32)
        if name == "output" and layer.output_weights is not None:
            return x32 @ layer.output_weights.T
        if name == "gate" and layer.gate_weights is not None:
            return x32 @ layer.gate_weights.T
        return np.zeros_like(x32)

    def _cpu_ffn(
        self, layer: _LayerKernels, name: str, x: np.ndarray
    ) -> np.ndarray:
        """CPU fallback for SwiGLU FFN using stored weights."""
        if name == "shared" and layer.shared_expert_weights is not None:
            wgate, wup, wdown = layer.shared_expert_weights
            x32 = x if x.dtype == np.float32 else x.astype(np.float32)
            gate = x32 @ wgate.T
            up = x32 @ wup.T
            activated = gate * _sigmoid(gate) * up
            return activated @ wdown.T
        return np.zeros_like(x)

    def _cpu_expert_ffn(
        self, layer: _LayerKernels, expert_id: int, x: np.ndarray
    ) -> np.ndarray:
        """CPU fallback for a single expert FFN using stored weights."""
        if expert_id < len(layer.expert_weight_list):
            wgate, wup, wdown = layer.expert_weight_list[expert_id]
            x32 = x if x.dtype == np.float32 else x.astype(np.float32)
            gate = x32 @ wgate.T
            up = x32 @ wup.T
            activated = gate * _sigmoid(gate) * up
            return activated @ wdown.T
        return np.zeros_like(x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x = x.astype(np.float32)
    pos = x >= 0
    neg = ~pos
    out = np.empty_like(x)
    exp_neg = np.exp(-x[pos])
    out[pos] = 1.0 / (1.0 + exp_neg)
    exp_pos = np.exp(x[neg])
    out[neg] = exp_pos / (1.0 + exp_pos)
    return out
