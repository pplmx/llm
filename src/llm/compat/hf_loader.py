"""
HuggingFace Model Loader.

Provides `from_pretrained` functionality for loading HuggingFace models
into our DecoderModel format.
"""

import json
import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from llm.compat.weight_mapping import (
    convert_hf_to_combined_qkv,
    convert_hf_weights,
    detect_architecture,
    expand_layer_mapping,
    get_config_mapping,
    get_weight_mapping,
)
from llm.models.decoder import DecoderModel
from llm.runtime import ModelFactory
from llm.utils.common import resolve_device

logger = logging.getLogger(__name__)

# Hf checkpoints ship benign non-persistent buffers we recompute
# at construction instead of loading. Keys ending in any of these suffixes are
# tolerated (warned about, not rejected) by the unconsumed-key guard.
_BENIGN_NONPERSISTENT_BUFFER_SUFFIXES = (
    # RoPE inverse frequencies — HF (Llama/Mistral) persists the buffer, but
    # our ``RoPE`` registers it ``persistent=False`` and recomputes it from
    # ``rope_theta`` at construction.
    ".self_attn.rotary_emb.inv_freq",
)


@runtime_checkable
class _SizedAttention(Protocol):
    """Structural type for attention backends exposing the HF config dims."""

    num_heads: int
    num_kv_heads: int
    head_dim: int


def from_pretrained(
    model_path: str | Path,
    device: str | torch.device = "auto",
    dtype: torch.dtype | None = None,
    trust_remote_code: bool = False,
    *,
    revision: str | None = None,
) -> DecoderModel:
    """
    Load a pretrained model from HuggingFace format.

    Supports loading from:
    - Local directory with config.json and model weights
    - HuggingFace Hub model ID (requires huggingface_hub)

    When loading from the Hub, only ``*.json`` and ``*.safetensors`` are
    downloaded. ``*.bin`` files are intentionally skipped because they are
    pickled and can execute arbitrary code on load. Local ``*.bin`` files
    are still accepted (you opted into that file by putting it on disk).

    **This loader never executes remote code**, with or without
    ``trust_remote_code``: it downloads a config and safetensors weights and
    builds the model itself, so there is no ``auto_map`` custom-module path to
    gate. That is also why the flag is a no-op (see its entry below) — passing
    ``True`` does NOT enable remote code, and passing ``False`` is not what keeps
    you safe, the format restriction is.

    Args:
        model_path: Local path or HuggingFace model ID.
        device: Device to load model on ("auto", "cuda", "cpu").
        dtype: Data type for model weights.
        trust_remote_code: Accepted for signature compatibility with
            ``transformers.from_pretrained`` and **currently ignored**. The
            docstring previously said "Whether to trust remote code", which
            implies it has an effect: a caller passing ``True`` expecting custom
            model code to load would silently get the standard path, and one
            passing ``False`` might believe it is what prevents code execution.
            Neither is true — see the paragraph above. Kept (rather than
            removed) so existing calls do not break.
        revision: HF Hub revision (tag / branch / commit) to pin when
            loading from the Hub. Defaults to ``None`` (HF's default branch).

    Returns:
        Loaded DecoderModel.
    """
    model_path = Path(model_path)

    # Determine if local or Hub
    if model_path.exists():
        return _load_from_local(model_path, device, dtype)
    else:
        return _load_from_hub(str(model_path), device, dtype, trust_remote_code, revision)


def _load_from_local(
    model_dir: Path,
    device: str | torch.device,
    dtype: torch.dtype | None,
) -> DecoderModel:
    """Load model from local directory."""
    # Load config
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open(encoding="utf-8") as f:
        hf_config = json.load(f)

    logger.info(f"Loading model from {model_dir}")
    logger.info(f"Model type: {hf_config.get('model_type', 'unknown')}")

    # Detect architecture and get our config
    architecture = detect_architecture(hf_config)
    our_config = get_config_mapping(hf_config)

    # Mixtral is MoE; our weight mapping is dense-only, so loading one would
    # build a DENSE model and silently drop every expert/router tensor, then
    # run with all of them at RANDOM init — garbage output with warnings only
    # . Refuse loudly rather than advertise broken support.
    if architecture == "mixtral":
        raise NotImplementedError(
            "Mixtral (block-sparse MoE) is not supported by from_pretrained: the "
            "weight mapping is dense-only and would silently discard every "
            "expert/router tensor. Use a dense architecture (llama, mistral, "
            "qwen) or load the model via llm train with an explicit MoE config."
        )

    # Unknown model_type (gpt2, gemma, baichuan, ...): the mapping has no rules
    # for it. Loading with strict=False used to leave EVERY unmapped weight at
    # random init — garbage generation with only warning logs (compat
    # fix). Refuse loudly, mirroring the Mixtral rejection.
    if architecture == "unknown":
        raise NotImplementedError(
            f"model_type {hf_config.get('model_type', '<missing>')!r} is not supported by "
            "from_pretrained: the weight mapping has no rules for it and would leave every "
            "weight at random init. Supported: llama, mistral, qwen, qwen2."
        )

    logger.info(f"Detected architecture: {architecture}")

    # Determine dtype
    if dtype is None:
        torch_dtype = hf_config.get("torch_dtype", "float16")
        if torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        elif torch_dtype == "float16":
            dtype = torch.float16
        else:
            dtype = torch.float32

    # Determine device
    device = str(resolve_device(device))

    # Create model
    model = ModelFactory.build(
        "decoder",
        vocab_size=our_config["vocab_size"],
        hidden_size=our_config["hidden_size"],
        num_layers=our_config["num_layers"],
        num_heads=our_config["num_heads"],
        max_seq_len=our_config["max_seq_len"],
        num_kv_heads=our_config.get("num_kv_heads"),
        intermediate_size=our_config.get("intermediate_size"),
        norm_eps=our_config.get("rms_norm_eps", 1e-5),
        # Honor the persisted ``attn_impl`` (our publisher) so an MLA model
        # roundtrips as MLA; external real-Llama/Mistral
        # checkpoints have no such key and default to MHA.
        attn_impl=our_config.get("attn_impl", "mha"),
        # Honor the persisted ``use_glu`` (our publisher) or default to True
        # for external real-Llama/Mistral checkpoints. Hardcoding True here
        # rebuilt a GLU MLP for a DEFAULT non-GLU model and left every
        # ``gate_proj`` at random init.
        use_glu=our_config.get("use_glu", True),
        mlp_impl="mlp",
        mlp_activation=our_config.get("mlp_activation", "silu"),
        pos_encoding_learned=our_config.get("pos_encoding_learned", False),
        norm_impl=our_config.get("norm_impl", "layer_norm"),
        norm_first=our_config.get("norm_first", True),
        use_rope=our_config.get("use_rope", True),
        rope_theta=our_config.get("rope_theta", 10000.0),
        use_alibi=our_config.get("use_alibi", False),
        # The sqrt(hidden_size) embedding scale is this project's convention;
        # external HF checkpoints are unscaled. Without this flag the loaded
        # weights ran through a scaled embedding path and produced a different
        # function with identical shapes (measured max|logit| 0.787 vs the
        # transformers reference on a 2-layer Llama, different argmax).
        scale_embeddings=our_config.get("scale_embeddings", False),
        # Sliding-window attention (Mistral) — threaded from the config's
        # ``sliding_window``; absent/None runs full-context.
        window_size=our_config.get("window_size"),
        # Sparse/streaming attention scheme — restored from the persisted
        # ``attn_sparse`` so a sparse model does not silently become dense on
        # reload. Absent/None means dense attention.
        attn_sparse=our_config.get("attn_sparse"),
        qkv_bias=our_config.get("qkv_bias", False),
        mlp_bias=our_config.get("mlp_bias", False),
        lm_head_bias=our_config.get("lm_head_bias", False),
        device=device,
        dtype=dtype,
    )

    from llm.models.decoder import DecoderModel

    if not isinstance(model, DecoderModel):
        raise TypeError(f"decoder model factory returned {type(model).__name__}, expected DecoderModel")

    # Load weights
    state_dict = _load_weights(model_dir)

    # Convert weight names
    converted_state_dict = convert_hf_weights(
        state_dict,
        architecture=architecture,
        num_layers=our_config["num_layers"],
    )

    # Loud-fail guard: HF tensors the mapping does NOT consume
    # must not be silently dropped — that is exactly how a partially-mapped
    # (but config-declared-supported) checkpoint used to load into a model
    # whose un-mapped weights stayed at RANDOM init with warnings only. The
    # GGUF loader already raises on the same condition.
    #
    # not every unmapped key is a genuine foreign weight. Real
    # Llama/Mistral checkpoints ship benign **non-persistent** buffers that we
    # recompute at construction rather than load:
    #   * ``*.self_attn.rotary_emb.inv_freq`` — HF persists the RoPE inverse
    #     frequency buffer, but our ``RoPE`` registers it with
    #     ``persistent=False`` and recomputes it from ``rope_theta`` at
    #     construction. Rejecting it would refuse to load every real
    #     Llama/Mistral dump. Tolerate (and note) these instead of failing.
    # Everything else is still treated as a real drop and raises below.
    mapped_hf = expand_layer_mapping(get_weight_mapping(architecture), our_config["num_layers"])
    unconsumed = [
        hf_name
        for hf_name in state_dict
        if hf_name not in mapped_hf and hf_name.replace(".bias", ".weight") not in mapped_hf
    ]
    benign_unconsumed = [k for k in unconsumed if k.endswith(_BENIGN_NONPERSISTENT_BUFFER_SUFFIXES)]
    foreign_unconsumed = [k for k in unconsumed if k not in benign_unconsumed]
    if benign_unconsumed:
        logger.warning(
            "ignoring %d benign non-persistent buffer(s) not needed by this model "
            "(recomputed at construction; first: %s)",
            len(benign_unconsumed),
            sorted(benign_unconsumed)[:3],
        )
    if foreign_unconsumed:
        raise ValueError(
            f"checkpoint has {len(foreign_unconsumed)} weight(s) the {architecture!r} mapping does not cover "
            f"(first: {sorted(foreign_unconsumed)[:5]}); refusing to silently drop them at random init"
        )

    # Concatenate HF's separate q/k/v projections into our combined
    # ``qkv_proj`` (MHA uses one Linear; HF Llama uses three). Without
    # this step ``load_state_dict`` would warn about a missing
    # ``qkv_proj.weight`` and the model would run with random init on
    # the attention path.
    attn0 = model.transformer_blocks[0].self_attn
    if not isinstance(attn0, _SizedAttention):
        raise TypeError(f"attention backend {type(attn0).__name__} must expose num_heads/num_kv_heads/head_dim")
    converted_state_dict = convert_hf_to_combined_qkv(
        converted_state_dict,
        num_layers=our_config["num_layers"],
        num_heads=attn0.num_heads,
        num_kv_heads=attn0.num_kv_heads,
        head_dim=attn0.head_dim,
    )

    # Loud-fail guard: an MLA checkpoint must NEVER silently
    # rebuild as MHA (or vice versa) — every MLA tensor would be dropped by
    # ``load_state_dict(strict=False)`` leaving attention at random init, the
    # exact silent-weight-drop class rejects loudly for Mixtral.
    # Detect by whether the state dict carries MLA-only parameters.
    mla_key_prefixes = (
        ".self_attn.latents",
        ".self_attn.latent_q_proj",
        ".self_attn.latent_v_proj",
        ".self_attn.latent_output_proj",
        ".self_attn.input_kv_proj",
    )
    has_mla_weights = any(k.endswith(mla_key_prefixes) for k in converted_state_dict)
    from llm.core.attn.mla import MultiLatentAttention

    is_mla_model = isinstance(attn0, MultiLatentAttention)
    if has_mla_weights and not is_mla_model:
        raise ValueError(
            "Checkpoint contains MLA attention tensors (latents / latent_*_proj / "
            "input_kv_proj) but the rebuilt model is MHA. This checkpoint was "
            "saved from an MLA model whose 'attn_impl' was not persisted; refusing "
            "to silently run with random-init attention."
        )
    if is_mla_model and not has_mla_weights:
        raise ValueError(
            "Config declares attn_impl='mla' but the checkpoint contains no MLA "
            "attention tensors — pointing at an MHA checkpoint, or the weights "
            "were not saved from this architecture."
        )

    # Load into model
    missing, unexpected = model.load_state_dict(converted_state_dict, strict=False)

    # Tied embeddings (``tie_word_embeddings``): HF checkpoints that tie the
    # LM head to the input embeddings ship NO ``lm_head.weight``. The
    # DecoderModel always allocates a separate linear head, so a tied
    # checkpoint left it at RANDOM init with only a Missing-keys warning —
    # silently garbage generation. When the head key is absent
    # but the embedding tensor is present, copy the embeddings into the head
    # (standard HF tying semantics).
    if "lm_head.weight" in missing and "embedding_layer.token_embeddings.weight" in converted_state_dict:
        embedding_weight = converted_state_dict["embedding_layer.token_embeddings.weight"]
        head_shape = tuple(model.lm_head.weight.shape)
        if tuple(embedding_weight.shape) == head_shape:
            with torch.no_grad():
                model.lm_head.weight.copy_(embedding_weight)
            missing = [k for k in missing if k != "lm_head.weight"]
            logger.info("Tied embeddings: copied input embeddings into lm_head (tie_word_embeddings).")
        else:
            logger.warning(
                "Checkpoint is tied (no lm_head.weight) but embedding shape %s "
                "does not match the LM head shape %s; leaving lm_head at its "
                "initialization.",
                tuple(embedding_weight.shape),
                head_shape,
            )

    if missing:
        # Loud, like the GGUF loader: a checkpoint the config
        # declared SUPPORTED but whose tensors do not fully cover the model
        # leaves submodules at RANDOM init — garbage generation with a warning
        # is a silent misconfiguration, not a recoverable condition.
        raise ValueError(
            f"checkpoint is missing {len(missing)} model key(s) "
            f"(first: {sorted(missing)[:5]}); the file's tensors do not cover "
            f"the architecture described by its config"
        )
    if unexpected:
        raise ValueError(
            f"checkpoint has {len(unexpected)} key(s) the model does not have "
            f"(first: {sorted(unexpected)[:5]}); refusing to silently drop them"
        )

    logger.info(f"Model loaded successfully to {device} with dtype {dtype}")

    from llm.models.decoder import DecoderModel

    if not isinstance(model, DecoderModel):
        raise TypeError(f"loaded model must be a DecoderModel, got {type(model).__name__}")
    return model


def _load_from_hub(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype | None,
    trust_remote_code: bool,  # noqa: ARG001 - reserved for future HF Hub auth
    revision: str | None = None,
) -> DecoderModel:
    """Load model from HuggingFace Hub."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required to load models from Hub. Install with: pip install huggingface_hub"
        )

    logger.info(f"Downloading model from Hub: {model_id}")

    # Download model files
    # Note: `.bin` is intentionally excluded because PyTorch bin files are pickled
    # and execute arbitrary code on load. Safetensors is the safe, modern format
    # and is what every current HF model ships. See ``from_pretrained`` docstring.
    local_dir = snapshot_download(
        repo_id=model_id,
        allow_patterns=["*.json", "*.safetensors"],
        revision=revision,
    )

    return _load_from_local(Path(local_dir), device, dtype)


def _load_weights(model_dir: Path) -> dict[str, Any]:
    """
    Load weights from model directory.

    Supports both safetensors and PyTorch bin formats.
    """
    # Check for safetensors first (preferred)
    safetensor_files = list(model_dir.glob("*.safetensors"))
    if safetensor_files:
        return _load_safetensors(safetensor_files)

    # Fall back to PyTorch bin
    bin_files = list(model_dir.glob("*.bin"))
    if bin_files:
        return _load_pytorch_bins(bin_files)

    raise FileNotFoundError(f"No weight files found in {model_dir}")


def _load_safetensors(files: list[Path]) -> dict[str, Any]:
    """Load weights from safetensors files."""
    try:
        from safetensors import safe_open
    except ImportError:
        raise ImportError("safetensors is required to load .safetensors files. Install with: pip install safetensors")

    state_dict = {}
    for file_path in files:
        with safe_open(file_path, framework="pt") as f:
            for key in f.keys():  # noqa: SIM118 - safetensors API requires .keys()
                state_dict[key] = f.get_tensor(key)

    logger.info(f"Loaded {len(state_dict)} tensors from {len(files)} safetensors files")
    return state_dict


def _load_pytorch_bins(files: list[Path]) -> dict[str, Any]:
    """Load weights from PyTorch bin files."""
    state_dict = {}
    for file_path in files:
        partial = torch.load(file_path, map_location="cpu", weights_only=True)
        state_dict.update(partial)

    logger.info(f"Loaded {len(state_dict)} tensors from {len(files)} bin files")
    return state_dict


def list_supported_architectures() -> list[str]:
    """List supported model architectures.

    ``mistral`` is included (dense Mistral). ``mixtral`` is deliberately NOT:
    it is block-sparse MoE, which :func:`from_pretrained` rejects with a clear
    error rather than silently dropping every expert/router tensor.
    """
    return ["llama", "llama2", "llama3", "mistral", "qwen", "qwen2"]
