"""HuggingFace safetensors weight loader for Qwen3.5.

Loads pretrained weights from the HuggingFace hub format, mapping HF
naming conventions to our model structure. Supports:
- Sharded safetensors (35B: 14 shards) and single-shard (0.8B)
- model.language_model.* prefix (HF Qwen3.5 format)
- Merged expert tensors -> per-expert slicing
- Separate DeltaNet projections (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b)
- RMSNorm additive parameterization (1 + weight)
- Tied word embeddings
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

from ane_train.model.config import Qwen35Config


def _try_import_safetensors():
    """Import safetensors with a helpful error on failure."""
    try:
        from safetensors import safe_open
        return safe_open
    except ImportError:
        raise ImportError(
            "safetensors is required for weight loading. "
            "Install with: pip install safetensors"
        )


def _strip_prefix(hf_name: str) -> tuple[str, bool]:
    """Strip the model.language_model. prefix if present.

    Returns:
        (stripped_name, is_language_model) - the name with prefix removed,
        and whether it was a language model weight (vs vision/mtp).
    """
    if hf_name.startswith("model.language_model."):
        return hf_name[len("model.language_model."):], True
    # lm_head is at top level in 35B
    if hf_name == "lm_head.weight":
        return "lm_head.weight", True
    # Fallback: model.layers.* (older format without language_model nesting)
    if hf_name.startswith("model."):
        return hf_name[len("model."):], True
    return hf_name, False


# Norms that use additive parameterization: scale = (1 + weight)
# DeltaNet's gated norm (Qwen3_5RMSNormGated) is NOT additive.
_ADDITIVE_NORM_SUFFIXES = {
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "norm.weight",  # final_norm
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
}


def list_safetensor_files(model_dir: str | Path) -> list[Path]:
    """Find all safetensor shard files in a model directory."""
    model_dir = Path(model_dir)
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(
            f"No .safetensors files found in {model_dir}"
        )
    return files


def load_weight_index(model_dir: str | Path) -> Optional[dict[str, str]]:
    """Load the weight map from model.safetensors.index.json.

    Returns:
        Dict mapping parameter names to shard filenames, or None
        if no index file exists (single-shard model).
    """
    index_path = Path(model_dir) / "model.safetensors.index.json"
    if not index_path.exists():
        return None
    with open(index_path) as f:
        data = json.load(f)
    return data.get("weight_map", {})


def _set_param(obj, attr: str, tensor: np.ndarray) -> bool:
    """Set a parameter attribute on an object."""
    if hasattr(obj, attr):
        current = getattr(obj, attr)
        if isinstance(current, np.ndarray) and current.shape == tensor.shape and current.dtype == tensor.dtype:
            np.copyto(current, tensor)
        else:
            setattr(obj, attr, tensor)
        return True
    return False


def _navigate_to(model, path_parts: list[str]):
    """Navigate a model object via dotted path parts.

    Returns the object at the path, or None if navigation fails.
    """
    obj = model
    for part in path_parts:
        if part.isdigit():
            try:
                obj = obj[int(part)]
            except (IndexError, KeyError, TypeError):
                return None
        elif hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            return None
    return obj


def load_weights_into_model(
    model,
    model_dir: str | Path,
    config: Qwen35Config,
    dtype: np.dtype = np.float32,
    verbose: bool = True,
) -> dict[str, int]:
    """Load HuggingFace weights into our model.

    Supports sharded safetensors files. Handles the HF Qwen3.5 format
    including model.language_model.* prefix, merged expert tensors,
    separate DeltaNet projections, and additive RMSNorm parameterization.

    Args:
        model: Our Qwen35ForCausalLM model instance.
        model_dir: Path to HuggingFace model directory.
        config: Model configuration.
        dtype: Target numpy dtype (default fp32 for CPU).
        verbose: Print loading progress.

    Returns:
        Dict with counts: loaded, skipped, failed.
    """
    safe_open = _try_import_safetensors()
    model_dir = Path(model_dir)
    shard_files = list_safetensor_files(model_dir)

    loaded = 0
    skipped = 0
    failed = []

    for shard_idx, shard_path in enumerate(shard_files):
        if verbose:
            print(f"Loading shard {shard_idx + 1}/{len(shard_files)}: {shard_path.name}")

        with safe_open(str(shard_path), framework="pt") as f:
            for hf_name in f.keys():
                name, is_lm = _strip_prefix(hf_name)
                if not is_lm:
                    skipped += 1
                    continue

                t = f.get_tensor(hf_name)
                if dtype == np.float32:
                    tensor = t.float().numpy()
                elif dtype == np.float16:
                    tensor = t.half().numpy()
                else:
                    tensor = t.float().numpy().astype(dtype)

                ok = _load_single_weight(model, config, name, tensor)
                if ok:
                    loaded += 1
                else:
                    skipped += 1

    if verbose:
        print(f"Loaded {loaded} parameters, skipped {skipped}")
        if failed:
            for f_name in failed[:10]:
                print(f"  FAILED: {f_name}")

    # Pre-stack expert weights for batched decode if not already stacked
    # Fuse DeltaNet input projections for faster decode
    for layer in model.model.layers:
        if hasattr(layer, 'moe') and layer.moe.gate_up_stacked is None:
            layer.moe.prestack_weights()
        if hasattr(layer, 'delta_net') and layer.delta_net is not None:
            layer.delta_net.fuse_input_projections()
        if hasattr(layer, 'attention') and layer.attention is not None:
            layer.attention.fuse_qkv_projections()

    return {"loaded": loaded, "skipped": skipped, "failed": len(failed)}


def _load_single_weight(
    model, config: Qwen35Config, name: str, tensor: np.ndarray
) -> bool:
    """Load a single weight tensor into the model.

    Args:
        model: Qwen35ForCausalLM instance.
        name: Weight name with prefix stripped (e.g. "layers.0.input_layernorm.weight").
        tensor: Weight tensor as float32 numpy array.

    Returns:
        True if loaded, False if skipped.
    """
    # --- Top-level weights ---
    if name == "embed_tokens.weight":
        model.model.embed.weight = tensor
        if config.tie_word_embeddings:
            model.lm_head.weight = tensor
        return True

    if name == "norm.weight":
        model.model.final_norm.weight = (tensor.astype(np.float32) + 1.0).astype(tensor.dtype)
        return True

    if name == "lm_head.weight":
        if not config.tie_word_embeddings:
            model.lm_head.weight = tensor
        return True

    # --- Layer weights ---
    m = re.match(r"layers\.(\d+)\.(.*)", name)
    if not m:
        return False

    layer_idx = int(m.group(1))
    suffix = m.group(2)

    if layer_idx >= config.num_hidden_layers:
        return False

    layer = model.model.layers[layer_idx]
    layer_type = config.layer_types[layer_idx]

    # --- Norms (additive parameterization: scale = 1 + weight) ---
    if suffix == "input_layernorm.weight":
        layer.input_norm.weight = (tensor.astype(np.float32) + 1.0).astype(tensor.dtype)
        return True
    if suffix == "post_attention_layernorm.weight":
        layer.post_attn_norm.weight = (tensor.astype(np.float32) + 1.0).astype(tensor.dtype)
        return True

    # --- Full attention ---
    if layer_type == "full_attention" and suffix.startswith("self_attn."):
        return _load_attn_weight(layer.attention, suffix, tensor)

    # --- DeltaNet ---
    if layer_type == "linear_attention" and suffix.startswith("linear_attn."):
        return _load_deltanet_weight(layer.delta_net, config, suffix, tensor)

    # --- MoE ---
    if suffix.startswith("mlp."):
        return _load_moe_weight(layer.moe, config, suffix, tensor)

    return False


def _load_attn_weight(attn, suffix: str, tensor: np.ndarray) -> bool:
    """Load a full attention weight."""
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

    # Q/K norms use additive parameterization
    if "norm" in obj_name:
        tensor = (tensor.astype(np.float32) + 1.0).astype(tensor.dtype)

    return _set_param(obj, attr, tensor)


def _load_deltanet_weight(
    delta_net, config: Qwen35Config, suffix: str, tensor: np.ndarray
) -> bool:
    """Load a DeltaNet weight.

    HF uses separate projections (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b)
    and conv1d naming. Our model uses either the same separate projections
    or combined in_proj_qkvz / in_proj_ba depending on the wrapper.
    """
    # Simple direct mappings
    simple_map = {
        "linear_attn.A_log": "A_log",
        "linear_attn.dt_bias": "dt_bias",
        "linear_attn.out_proj.weight": None,  # handled below
    }

    if suffix == "linear_attn.A_log":
        return _set_param(delta_net, "A_log", tensor)
    if suffix == "linear_attn.dt_bias":
        return _set_param(delta_net, "dt_bias", tensor)

    # Output projection
    if suffix == "linear_attn.out_proj.weight":
        return _set_param(delta_net.out_proj, "weight", tensor)

    # DeltaNet norm (Qwen3_5RMSNormGated - NOT additive parameterization)
    if suffix == "linear_attn.norm.weight":
        return _set_param(delta_net.norm, "weight", tensor)

    # Conv1d (HF uses conv1d, may need squeeze)
    if suffix == "linear_attn.conv1d.weight":
        if tensor.ndim == 3:
            tensor = tensor.squeeze(1)  # [C, 1, K] -> [C, K]
        return _set_param(delta_net.conv, "weight", tensor)
    if suffix == "linear_attn.conv1d.bias":
        return _set_param(delta_net.conv, "bias", tensor)

    # Separate DeltaNet projections (HF format for both 0.8B and 35B)
    proj_map = {
        "linear_attn.in_proj_qkv.weight": "in_proj_qkv",
        "linear_attn.in_proj_z.weight": "in_proj_z",
        "linear_attn.in_proj_a.weight": "in_proj_a",
        "linear_attn.in_proj_b.weight": "in_proj_b",
    }
    if suffix in proj_map:
        attr_name = proj_map[suffix]
        obj = getattr(delta_net, attr_name, None)
        if obj is None:
            return False
        # LinearLayer with .weight attribute
        if hasattr(obj, "weight"):
            return _set_param(obj, "weight", tensor)
        # Raw ndarray attribute (e.g. wrapper stores _qkv_weight directly)
        if isinstance(obj, np.ndarray):
            return _set_param(delta_net, attr_name, tensor)
        return False

    # Legacy combined projections (in case model uses them)
    if suffix == "linear_attn.in_proj_qkvz.weight":
        if hasattr(delta_net, "in_proj_qkvz"):
            return _set_param(delta_net.in_proj_qkvz, "weight", tensor)
    if suffix == "linear_attn.in_proj_ba.weight":
        if hasattr(delta_net, "in_proj_ba"):
            return _set_param(delta_net.in_proj_ba, "weight", tensor)
    if suffix == "linear_attn.conv.weight":
        if tensor.ndim == 3:
            tensor = tensor.squeeze(1)
        return _set_param(delta_net.conv, "weight", tensor)
    if suffix == "linear_attn.conv.bias":
        return _set_param(delta_net.conv, "bias", tensor)

    return False


def _load_moe_weight(
    moe, config: Qwen35Config, suffix: str, tensor: np.ndarray
) -> bool:
    """Load MoE weights.

    HF stores experts as merged tensors:
      mlp.experts.gate_up_proj: [num_experts, intermediate_size*2, hidden_size]
      mlp.experts.down_proj: [num_experts, hidden_size, intermediate_size]

    We store them as individual expert objects, so we slice the merged tensor.

    HF shared expert uses separate gate_proj + up_proj, while our model
    uses combined gate_up_proj. We handle both.
    """
    # Router
    if suffix == "mlp.gate.weight":
        return _set_param(moe.router, "weight", tensor)

    # Shared expert gate
    if suffix == "mlp.shared_expert_gate.weight":
        return _set_param(moe.shared_expert.gate, "weight", tensor)

    # Shared expert projections
    if suffix == "mlp.shared_expert.gate_up_proj.weight":
        return _set_param(moe.shared_expert.ffn.gate_up_proj, "weight", tensor)
    if suffix == "mlp.shared_expert.down_proj.weight":
        return _set_param(moe.shared_expert.ffn.down_proj, "weight", tensor)

    # HF separate gate_proj + up_proj for shared expert
    # Need to store and combine when both are available
    if suffix == "mlp.shared_expert.gate_proj.weight":
        moe.shared_expert.ffn._pending_gate_weight = tensor
        # Check if up is already pending
        if hasattr(moe.shared_expert.ffn, "_pending_up_weight"):
            combined = np.concatenate([tensor, moe.shared_expert.ffn._pending_up_weight], axis=0)
            _set_param(moe.shared_expert.ffn.gate_up_proj, "weight", combined)
            del moe.shared_expert.ffn._pending_up_weight
            del moe.shared_expert.ffn._pending_gate_weight
        return True

    if suffix == "mlp.shared_expert.up_proj.weight":
        moe.shared_expert.ffn._pending_up_weight = tensor
        if hasattr(moe.shared_expert.ffn, "_pending_gate_weight"):
            combined = np.concatenate([moe.shared_expert.ffn._pending_gate_weight, tensor], axis=0)
            _set_param(moe.shared_expert.ffn.gate_up_proj, "weight", combined)
            del moe.shared_expert.ffn._pending_gate_weight
            del moe.shared_expert.ffn._pending_up_weight
        return True

    # Merged expert tensors: mlp.experts.gate_up_proj, mlp.experts.down_proj
    # Store the stacked array directly on the MoE block for batched decode,
    # and point individual expert weights to views of the stacked array.
    if suffix == "mlp.experts.gate_up_proj":
        # tensor: [num_experts, intermediate_size*2, hidden_size]
        num_experts = tensor.shape[0]
        # Ensure contiguous for fast indexing
        tensor = np.ascontiguousarray(tensor)
        moe.gate_up_stacked = tensor
        for i in range(min(num_experts, len(moe.experts))):
            moe.experts[i].gate_up_proj.weight = tensor[i]
        return True

    if suffix == "mlp.experts.down_proj":
        # tensor: [num_experts, hidden_size, intermediate_size]
        num_experts = tensor.shape[0]
        tensor = np.ascontiguousarray(tensor)
        moe.down_stacked = tensor
        for i in range(min(num_experts, len(moe.experts))):
            moe.experts[i].down_proj.weight = tensor[i]
        return True

    # Per-expert weights (older/alternative format)
    expert_match = re.match(
        r"mlp\.experts\.(\d+)\.(gate_up_proj|down_proj)\.weight", suffix
    )
    if expert_match:
        expert_idx = int(expert_match.group(1))
        proj = expert_match.group(2)
        if expert_idx < len(moe.experts):
            return _set_param(getattr(moe.experts[expert_idx], proj), "weight", tensor)
        return False

    return False


def get_total_params(config: Qwen35Config) -> dict[str, int]:
    """Calculate total parameter counts by component.

    Returns:
        Dict with parameter counts for each component.
    """
    h = config.hidden_size
    v = config.vocab_size
    n_layers = config.num_hidden_layers

    # Embedding + LM head
    embed_params = v * h  # embed_tokens
    lm_head_params = v * h if not config.tie_word_embeddings else 0
    final_norm_params = h

    # Per-layer counts (depend on layer type)
    attn_params_per_layer = (
        h * (config.num_attention_heads * config.head_dim * 2)  # q_proj (includes gate)
        + h * (config.num_key_value_heads * config.head_dim)    # k_proj
        + h * (config.num_key_value_heads * config.head_dim)    # v_proj
        + (config.num_attention_heads * config.head_dim) * h    # o_proj
        + config.head_dim * 2                                    # q_norm + k_norm
    )

    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim

    # DeltaNet with separate projections
    qkv_dim = key_dim * 2 + value_dim  # Q + K + V
    z_dim = value_dim                   # Z (output gate)
    a_dim = config.linear_num_value_heads  # alpha gate per v_head
    b_dim = config.linear_num_value_heads  # beta gate per v_head

    deltanet_params_per_layer = (
        h * qkv_dim            # in_proj_qkv
        + h * z_dim            # in_proj_z
        + h * a_dim            # in_proj_a
        + h * b_dim            # in_proj_b
        + qkv_dim * config.linear_conv_kernel_dim  # conv1d weight (no bias in 35B)
        + config.linear_num_value_heads  # A_log
        + config.linear_num_value_heads  # dt_bias
        + config.linear_value_head_dim   # norm
        + value_dim * h                  # out_proj
    )

    expert_params = (
        h * config.moe_intermediate_size * 2  # gate_up_proj
        + config.moe_intermediate_size * h    # down_proj
    )
    moe_params_per_layer = (
        config.num_experts * expert_params                    # all experts
        + config.num_experts * h                              # router
        + h * config.shared_expert_intermediate_size * 2      # shared gate+up
        + config.shared_expert_intermediate_size * h          # shared down
        + h                                                    # shared_expert_gate
    )

    norm_per_layer = h * 2  # input_norm + post_attn_norm

    n_attn = config.num_full_attention_layers
    n_delta = config.num_linear_attention_layers

    return {
        "embedding": embed_params,
        "lm_head": lm_head_params,
        "final_norm": final_norm_params,
        "attention_layers": attn_params_per_layer * n_attn,
        "deltanet_layers": deltanet_params_per_layer * n_delta,
        "moe_layers": moe_params_per_layer * n_layers,
        "layer_norms": norm_per_layer * n_layers,
        "total": (
            embed_params + lm_head_params + final_norm_params
            + attn_params_per_layer * n_attn
            + deltanet_params_per_layer * n_delta
            + moe_params_per_layer * n_layers
            + norm_per_layer * n_layers
        ),
    }
