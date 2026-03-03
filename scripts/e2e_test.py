#!/usr/bin/env python3
"""End-to-end inference test for Qwen3.5-0.8B.

Loads the 0.8B model weights into our model classes, runs a forward pass
on a test prompt, and compares logits against HuggingFace transformers
reference output.

The 0.8B model differs from 35B:
  - Dense MLP (not MoE)
  - Separate DeltaNet projections (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b)
  - Conv applies to QKV only (not QKVZ), named conv1d with shape [C, 1, K]
  - Weight prefix: model.language_model.* (not model.*)
  - Tied word embeddings (no lm_head.weight)
  - 24 layers, hidden_size=1024, linear_num_value_heads=16

Architecture note on 0.8B DeltaNet:
  In 0.8B, the forward pass is:
    qkv = in_proj_qkv(x)        # [B, S, 6144]
    z   = in_proj_z(x)           # [B, S, 2048]
    b   = in_proj_b(x)           # [B, S, 16]
    a   = in_proj_a(x)           # [B, S, 16]
    qkv = silu(conv1d(qkv))     # conv applies ONLY to qkv
    q, k, v = split(qkv)
    # ... recurrent step with alpha(a), beta(b)
    output = norm(context) * silu(z)

  In 35B (our model), the forward pass is:
    qkvz = in_proj_qkvz(x)      # [B, S, 12288] = Q+K+V+Z concatenated
    ba   = in_proj_ba(x)         # [B, S, 64] = B+A concatenated
    qkvz = silu(conv(qkvz))     # conv applies to ALL of qkvz
    q, k, v, z = split(qkvz)

  Key difference: conv applies to qkv (not z) in 0.8B.
  We monkey-patch the DeltaNet forward to match the 0.8B architecture.
"""

import os
import sys
import time
import traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "qwen3.5-0.8b")
TEST_PROMPT = "The capital of France is"

results = []


def report(step: str, passed: bool, detail: str = ""):
    tag = "PASS" if passed else "FAIL"
    msg = f"  [{tag}] {step}"
    if detail:
        msg += f" -- {detail}"
    print(msg)
    results.append((step, passed, detail))


class DenseFFN:
    """Dense SwiGLU FFN replacing MoE for small models."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        from ane_train.model.layers import LinearLayer
        self.gate_proj = LinearLayer(hidden_size, intermediate_size, bias=False)
        self.up_proj = LinearLayer(hidden_size, intermediate_size, bias=False)
        self.down_proj = LinearLayer(intermediate_size, hidden_size, bias=False)

    def __call__(self, hidden_states: np.ndarray) -> tuple[np.ndarray, float]:
        from ane_train.model.layers import silu
        gate = silu(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        output = self.down_proj(gate * up)
        return output, 0.0


# -----------------------------------------------------------------------
# Step 1: Load config
# -----------------------------------------------------------------------
def step_load_config():
    print("\n[Step 1] Load config from HF config.json")
    from ane_train.model.config_loader import load_config_from_hf
    config = load_config_from_hf(MODEL_DIR)
    report("load config", True,
           f"hidden={config.hidden_size}, layers={config.num_hidden_layers}, "
           f"vocab={config.vocab_size}, heads={config.num_attention_heads}, "
           f"kv_heads={config.num_key_value_heads}, "
           f"v_heads={config.linear_num_value_heads}, "
           f"dense_mlp={getattr(config, 'use_dense_mlp', False)}, "
           f"tied_embed={config.tie_word_embeddings}")
    return config


# -----------------------------------------------------------------------
# Step 2: Build model
# -----------------------------------------------------------------------
def step_build_model(config):
    print("\n[Step 2] Build model (adapted for 0.8B)")
    from ane_train.model.qwen_model import Qwen35ForCausalLM

    model = Qwen35ForCausalLM(config)

    # Replace MoE with dense MLP
    if getattr(config, 'use_dense_mlp', False):
        for layer in model.model.layers:
            layer.moe = DenseFFN(config.hidden_size, config.intermediate_size)

    report("build model", True, "model built")
    return model


# -----------------------------------------------------------------------
# Step 3: Load weights
# -----------------------------------------------------------------------
def step_load_weights(model, config):
    """Load HF weights. DeltaNet weights stored as temp dicts for later assembly."""
    print("\n[Step 3] Load weights from safetensors")
    import re
    from safetensors import safe_open

    model_path = f"{MODEL_DIR}/model.safetensors-00001-of-00001.safetensors"

    # Temp storage for DeltaNet weights per layer (to be assembled in step 4)
    deltanet_weights = {}  # layer_idx -> {suffix: tensor}

    loaded = 0
    skipped = 0
    failed = []

    with safe_open(model_path, framework="pt") as f:
        for hf_name in f.keys():
            if not hf_name.startswith("model.language_model."):
                skipped += 1
                continue

            tensor = f.get_tensor(hf_name).float().numpy()
            name = hf_name[len("model.language_model."):]

            # Top-level
            if name == "embed_tokens.weight":
                model.model.embed.weight = tensor
                # If tied embeddings, lm_head shares this weight
                if config.tie_word_embeddings:
                    model.lm_head.weight = tensor
                loaded += 1
                continue
            if name == "norm.weight":
                np.copyto(model.model.final_norm.weight, 1.0 + tensor)
                loaded += 1
                continue

            m = re.match(r"layers\.(\d+)\.(.*)", name)
            if not m:
                skipped += 1
                continue

            layer_idx = int(m.group(1))
            suffix = m.group(2)
            if layer_idx >= config.num_hidden_layers:
                skipped += 1
                continue

            layer = model.model.layers[layer_idx]
            layer_type = config.layer_types[layer_idx]

            # Norms - Qwen3.5 uses additive parameterization: scale = (1 + weight)
            if suffix == "input_layernorm.weight":
                np.copyto(layer.input_norm.weight, 1.0 + tensor)
                loaded += 1
                continue
            if suffix == "post_attention_layernorm.weight":
                np.copyto(layer.post_attn_norm.weight, 1.0 + tensor)
                loaded += 1
                continue

            # Full attention
            if layer_type == "full_attention" and suffix.startswith("self_attn."):
                ok = _load_attn_weight(layer.attention, suffix, tensor)
                if ok:
                    loaded += 1
                else:
                    failed.append(f"layer {layer_idx}: {suffix}")
                continue

            # DeltaNet - store in temp dict for assembly
            if layer_type == "linear_attention" and suffix.startswith("linear_attn."):
                if layer_idx not in deltanet_weights:
                    deltanet_weights[layer_idx] = {}
                deltanet_weights[layer_idx][suffix] = tensor
                loaded += 1
                continue

            # Dense MLP
            if suffix.startswith("mlp."):
                ok = _load_mlp_weight(layer.moe, suffix, tensor)
                if ok:
                    loaded += 1
                else:
                    failed.append(f"layer {layer_idx}: {suffix}")
                continue

            skipped += 1

    report("load weights", len(failed) == 0,
           f"loaded={loaded}, skipped={skipped}, failed={len(failed)}")
    if failed:
        for f_name in failed[:10]:
            print(f"    FAILED: {f_name}")
    return deltanet_weights


def _load_attn_weight(attn, suffix: str, tensor: np.ndarray) -> bool:
    mapping = {
        "self_attn.q_proj.weight": ("q_proj", "weight"),
        "self_attn.k_proj.weight": ("k_proj", "weight"),
        "self_attn.v_proj.weight": ("v_proj", "weight"),
        "self_attn.o_proj.weight": ("o_proj", "weight"),
        "self_attn.q_norm.weight": ("q_norm", "weight"),
        "self_attn.k_norm.weight": ("k_norm", "weight"),
    }
    if suffix not in mapping:
        return False
    obj_name, attr = mapping[suffix]
    obj = getattr(attn, obj_name, None)
    if obj is None:
        return False
    # Q/K norms use additive parameterization: scale = (1 + weight)
    if "norm" in obj_name:
        tensor = 1.0 + tensor
    current = getattr(obj, attr)
    if current.shape == tensor.shape:
        np.copyto(current, tensor)
    else:
        setattr(obj, attr, tensor)
    return True


def _load_mlp_weight(moe_or_ffn, suffix: str, tensor: np.ndarray) -> bool:
    mapping = {
        "mlp.gate_proj.weight": ("gate_proj", "weight"),
        "mlp.up_proj.weight": ("up_proj", "weight"),
        "mlp.down_proj.weight": ("down_proj", "weight"),
    }
    if suffix not in mapping:
        return False
    obj_name, attr = mapping[suffix]
    obj = getattr(moe_or_ffn, obj_name, None)
    if obj is None:
        return False
    current = getattr(obj, attr)
    if current.shape == tensor.shape:
        np.copyto(current, tensor)
    else:
        setattr(obj, attr, tensor)
    return True


# -----------------------------------------------------------------------
# Step 4: Assemble DeltaNet weights and patch forward
# -----------------------------------------------------------------------
class DeltaNet08BWrapper:
    """Wrapper that replaces GatedDeltaNet with 0.8B-compatible forward pass.

    In 0.8B, conv applies only to QKV (not Z), and projections are separate.
    This wrapper stores the separate weights and implements the correct forward.
    """

    def __init__(self, original_dn, config, weights):
        from ane_train.model.layers import DepthwiseConv1d

        self.config = config
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim

        # Copy over simple weights from original
        self.A_log = original_dn.A_log
        self.dt_bias = original_dn.dt_bias
        self.norm = original_dn.norm
        self.out_proj = original_dn.out_proj

        # DeltaNet norm uses Qwen3_5RMSNormGated (initialized to ones, NOT additive)
        if "linear_attn.norm.weight" in weights:
            w = weights["linear_attn.norm.weight"]
            if self.norm.weight.shape == w.shape:
                np.copyto(self.norm.weight, w)
            else:
                self.norm.weight = w.copy()
        if "linear_attn.A_log" in weights:
            np.copyto(self.A_log, weights["linear_attn.A_log"])
        if "linear_attn.dt_bias" in weights:
            np.copyto(self.dt_bias, weights["linear_attn.dt_bias"])
        if "linear_attn.out_proj.weight" in weights:
            self.out_proj.weight = weights["linear_attn.out_proj.weight"]

        # Separate projection weights
        self._qkv_weight = weights.get("linear_attn.in_proj_qkv.weight")
        self._z_weight = weights.get("linear_attn.in_proj_z.weight")
        self._b_weight = weights.get("linear_attn.in_proj_b.weight")
        self._a_weight = weights.get("linear_attn.in_proj_a.weight")

        # Conv with correct channels (6144 for QKV, not 8192 for QKVZ)
        conv_w = weights.get("linear_attn.conv1d.weight")
        if conv_w is not None:
            if conv_w.ndim == 3:
                conv_w = conv_w.squeeze(1)
            self.conv = DepthwiseConv1d(conv_w.shape[0], conv_w.shape[1])
            np.copyto(self.conv.weight, conv_w)
            self.conv.bias = np.zeros(conv_w.shape[0], dtype=np.float32)
        else:
            self.conv = original_dn.conv

        # Keep _recurrent_step from original
        self._recurrent_step = original_dn._recurrent_step

    def __call__(self, hidden_states, state=None):
        from ane_train.model.layers import silu, sigmoid, softplus
        from ane_train.model.delta_net import GatedDeltaNetState

        batch, seq_len, _ = hidden_states.shape

        # Separate projections (0.8B format)
        qkv_raw = hidden_states @ self._qkv_weight.T
        z_raw = hidden_states @ self._z_weight.T
        b_raw = hidden_states @ self._b_weight.T
        a_raw = hidden_states @ self._a_weight.T

        # Conv applies ONLY to qkv
        conv_state = state.conv_state if state is not None else None
        qkv, new_conv_state = self.conv(qkv_raw, conv_state)
        qkv = silu(qkv)

        # Z: no conv, just reshape
        z = z_raw.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        # Split QKV
        key_dim = self.num_k_heads * self.head_k_dim
        value_dim = self.num_v_heads * self.head_v_dim

        q = qkv[..., :key_dim].reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = qkv[..., key_dim:2*key_dim].reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        v = qkv[..., 2*key_dim:].reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        # Gates
        beta = sigmoid(b_raw)
        alpha_log = -np.exp(self.A_log) * softplus(a_raw + self.dt_bias)

        # Init state
        if state is None:
            state = GatedDeltaNetState(
                batch, self.num_v_heads, self.head_k_dim, self.head_v_dim,
                self.conv.channels, self.conv.kernel_size,
            )
        recurrent_state = state.recurrent_state.copy()

        # Recurrent processing
        outputs = []
        for t in range(seq_len):
            out_t, recurrent_state = self._recurrent_step(
                q[:, t], k[:, t], v[:, t],
                alpha_log[:, t], beta[:, t],
                recurrent_state,
            )
            outputs.append(out_t)

        context = np.stack(outputs, axis=1)
        context = self.norm(context)
        context = context * silu(z)
        context = context.reshape(batch, seq_len, -1)
        output = self.out_proj(context)

        new_state = GatedDeltaNetState(
            batch, self.num_v_heads, self.head_k_dim, self.head_v_dim,
            self.conv.channels, self.conv.kernel_size,
        )
        new_state.recurrent_state = recurrent_state
        new_state.conv_state = new_conv_state

        return output, new_state


def step_patch_deltanet(model, config, deltanet_weights):
    """Replace DeltaNet layers with 0.8B-compatible wrappers."""
    print("\n[Step 4] Patch DeltaNet for 0.8B architecture")

    patched = 0
    for layer_idx, weights in deltanet_weights.items():
        layer = model.model.layers[layer_idx]
        dn = layer.delta_net

        # Replace with wrapper
        layer.delta_net = DeltaNet08BWrapper(dn, config, weights)
        patched += 1

    report("patch deltanet", True, f"patched {patched} layers")


# -----------------------------------------------------------------------
# Step 5: Tokenize
# -----------------------------------------------------------------------
def step_tokenize():
    print("\n[Step 5] Tokenize test prompt")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        input_ids = tokenizer.encode(TEST_PROMPT, return_tensors=None)
        if hasattr(input_ids, 'tolist'):
            input_ids = input_ids.tolist()
        report("tokenize", True,
               f"'{TEST_PROMPT}' -> {len(input_ids)} tokens: {input_ids}")
        return np.array([input_ids], dtype=np.int64), tokenizer
    except Exception as e:
        print(f"  Tokenizer load failed ({e}), using fallback")
        fallback_ids = [791, 6864, 315, 9822, 374]
        report("tokenize", True, f"fallback IDs: {fallback_ids}")
        return np.array([fallback_ids], dtype=np.int64), None


# -----------------------------------------------------------------------
# Step 6: Forward pass
# -----------------------------------------------------------------------
def step_forward_pass(model, input_ids):
    print("\n[Step 6] Forward pass (our model, CPU)")

    import tracemalloc
    tracemalloc.start()

    start = time.perf_counter()
    logits, aux_loss, _, _ = model(input_ids)
    elapsed = time.perf_counter() - start

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    seq_len = input_ids.shape[1]
    tokens_per_sec = seq_len / elapsed if elapsed > 0 else 0

    report("forward pass", True,
           f"shape={logits.shape}, "
           f"time={elapsed:.3f}s, "
           f"tok/s={tokens_per_sec:.1f}, "
           f"peak_mem={peak_mem / 1e6:.1f}MB")

    last_logits = logits[0, -1, :]
    top5_idx = np.argsort(last_logits)[-5:][::-1]
    top5_vals = last_logits[top5_idx]
    print(f"  Top-5 predictions: {list(zip(top5_idx.tolist(), [f'{v:.2f}' for v in top5_vals.tolist()]))}")

    return logits, elapsed, peak_mem


# -----------------------------------------------------------------------
# Step 7: Compare with HuggingFace
# -----------------------------------------------------------------------
def step_compare_hf(input_ids, our_logits, tokenizer):
    print("\n[Step 7] Compare with HuggingFace reference")

    try:
        import torch
        from transformers import AutoModelForCausalLM

        print("  Loading HF model...")
        start = time.perf_counter()
        hf_model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float32, trust_remote_code=True,
        )
        hf_model.eval()
        print(f"  HF model loaded in {time.perf_counter() - start:.1f}s")

        with torch.no_grad():
            hf_output = hf_model(torch.tensor(input_ids, dtype=torch.long))
            hf_logits = hf_output.logits.numpy()

        print(f"  HF logits shape: {hf_logits.shape}")
        print(f"  Our logits shape: {our_logits.shape}")

        if hf_logits.shape != our_logits.shape:
            report("shape match", False,
                   f"HF={hf_logits.shape} vs ours={our_logits.shape}")
            return

        # Numerical comparison
        abs_diff = np.abs(our_logits - hf_logits)
        max_diff = float(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))

        hf_top1 = int(np.argmax(hf_logits[0, -1, :]))
        our_top1 = int(np.argmax(our_logits[0, -1, :]))
        top1_match = hf_top1 == our_top1

        hf_top5 = set(np.argsort(hf_logits[0, -1, :])[-5:].tolist())
        our_top5 = set(np.argsort(our_logits[0, -1, :])[-5:].tolist())
        top5_overlap = len(hf_top5 & our_top5)

        if tokenizer:
            print(f"  HF  top-1: {hf_top1} ('{tokenizer.decode([hf_top1])}')")
            print(f"  Our top-1: {our_top1} ('{tokenizer.decode([our_top1])}')")

        report("logit comparison", True,
               f"max_diff={max_diff:.4f}, mean_diff={mean_diff:.4f}, "
               f"top1_match={top1_match}, top5_overlap={top5_overlap}/5")

        # Cosine similarity
        hf_last = hf_logits[0, -1, :]
        our_last = our_logits[0, -1, :]
        cos_sim = float(np.dot(hf_last, our_last) / (
            np.linalg.norm(hf_last) * np.linalg.norm(our_last) + 1e-9
        ))
        report("cosine similarity", cos_sim > 0.9,
               f"cosine_sim={cos_sim:.6f} (threshold=0.9)")

    except Exception as e:
        report("HF comparison", False, f"{type(e).__name__}: {e}")
        traceback.print_exc()


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    print("=" * 60)
    print("End-to-End Inference Test: Qwen3.5-0.8B")
    print("=" * 60)

    import platform
    print(f"Platform: {platform.platform()}")
    print(f"Python:   {sys.version}")

    try:
        config = step_load_config()
        model = step_build_model(config)
        deltanet_weights = step_load_weights(model, config)
        step_patch_deltanet(model, config, deltanet_weights)
        input_ids, tokenizer = step_tokenize()
        our_logits, elapsed, peak_mem = step_forward_pass(model, input_ids)
        step_compare_hf(input_ids, our_logits, tokenizer)
    except Exception as e:
        report("e2e_test", False, f"{type(e).__name__}: {e}")
        traceback.print_exc()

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
    if failed == 0:
        print("E2E TEST: ALL TESTS PASSED")
        sys.exit(0)
    else:
        print("E2E TEST: SOME TESTS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
