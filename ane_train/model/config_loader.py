"""Load Qwen3.5 config from HuggingFace config.json.

Reads the text_config from a HF config.json and builds a Qwen35Config
with the correct dimensions for the specific model variant (0.8B, 35B, etc.).

The 0.8B model uses dense MLP (not MoE), so we add fields to distinguish.
"""

from __future__ import annotations

import json
from pathlib import Path

from ane_train.model.config import Qwen35Config


def load_config_from_hf(model_dir: str | Path) -> Qwen35Config:
    """Load a Qwen35Config from a HuggingFace model directory.

    Reads config.json, extracts text_config, and maps fields to our
    Qwen35Config dataclass. Handles differences between 0.8B (dense MLP)
    and 35B (MoE) variants.

    Args:
        model_dir: Path to HuggingFace model directory containing config.json.

    Returns:
        Qwen35Config with dimensions matching the model.
    """
    config_path = Path(model_dir) / "config.json"
    with open(config_path) as f:
        raw = json.load(f)

    tc = raw.get("text_config", raw)

    # Extract rope parameters (nested in 0.8B config)
    rope_params = tc.get("rope_parameters", {})

    # Determine if this is a dense MLP or MoE model
    has_moe = "num_experts" in tc
    intermediate_size = tc.get("intermediate_size", 3584)

    # Build layer_types list
    layer_types = tc.get("layer_types", [])
    if not layer_types:
        # Fallback: generate from full_attention_interval
        interval = tc.get("full_attention_interval", 4)
        n_layers = tc.get("num_hidden_layers", 24)
        layer_types = []
        for i in range(n_layers):
            if (i + 1) % interval == 0:
                layer_types.append("full_attention")
            else:
                layer_types.append("linear_attention")

    config = Qwen35Config(
        hidden_size=tc.get("hidden_size", 2048),
        num_hidden_layers=tc.get("num_hidden_layers", 40),
        vocab_size=tc.get("vocab_size", 248320),
        max_position_embeddings=tc.get("max_position_embeddings", 262144),
        num_attention_heads=tc.get("num_attention_heads", 16),
        num_key_value_heads=tc.get("num_key_value_heads", 2),
        head_dim=tc.get("head_dim", 256),
        attention_bias=tc.get("attention_bias", False),
        attention_dropout=tc.get("attention_dropout", 0.0),
        attn_output_gate=tc.get("attn_output_gate", True),
        linear_num_key_heads=tc.get("linear_num_key_heads", 16),
        linear_num_value_heads=tc.get("linear_num_value_heads", 32),
        linear_key_head_dim=tc.get("linear_key_head_dim", 128),
        linear_value_head_dim=tc.get("linear_value_head_dim", 128),
        linear_conv_kernel_dim=tc.get("linear_conv_kernel_dim", 4),
        # MoE fields - use defaults for dense models
        num_experts=tc.get("num_experts", 1) if has_moe else 1,
        num_experts_per_tok=tc.get("num_experts_per_tok", 1) if has_moe else 1,
        moe_intermediate_size=tc.get("moe_intermediate_size", intermediate_size),
        shared_expert_intermediate_size=tc.get(
            "shared_expert_intermediate_size", intermediate_size
        ),
        rope_theta=rope_params.get("rope_theta", tc.get("rope_theta", 10_000_000.0)),
        rope_type=rope_params.get("rope_type", tc.get("rope_type", "default")),
        partial_rotary_factor=rope_params.get(
            "partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)
        ),
        mrope_interleaved=rope_params.get(
            "mrope_interleaved", tc.get("mrope_interleaved", True)
        ),
        mrope_section=rope_params.get(
            "mrope_section", tc.get("mrope_section", [11, 11, 10])
        ),
        rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
        hidden_act=tc.get("hidden_act", "silu"),
        initializer_range=tc.get("initializer_range", 0.02),
        layer_types=layer_types,
        mlp_only_layers=tc.get("mlp_only_layers", []),
        mtp_num_hidden_layers=tc.get("mtp_num_hidden_layers", 1),
        mtp_use_dedicated_embeddings=tc.get("mtp_use_dedicated_embeddings", False),
        tie_word_embeddings=tc.get(
            "tie_word_embeddings", raw.get("tie_word_embeddings", False)
        ),
        dtype=tc.get("dtype", "bfloat16"),
    )

    # Store dense MLP intermediate size as an extra attribute
    if not has_moe:
        config.intermediate_size = intermediate_size
        config.use_dense_mlp = True
    else:
        config.intermediate_size = tc.get("intermediate_size", 0)
        config.use_dense_mlp = False

    return config
