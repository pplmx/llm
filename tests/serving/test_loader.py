"""Tests for serving checkpoint loader."""

import os
import pickle
import string

import pytest
import torch

from llm.serving.config import ServingConfig
from llm.serving.loader import (
    infer_num_layers,
    infer_vocab_size,
    load_model_and_tokenizer,
    load_training_checkpoint,
)
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer
from llm.training.distributed import model_state_dict


def test_infer_vocab_size_from_lm_head(tiny_model, tiny_config):
    state = model_state_dict(tiny_model)
    assert infer_vocab_size(state) == tiny_config.model.vocab_size


def test_infer_vocab_size_from_tied_embedding(tiny_model, tiny_config):
    """Regression: a config-less checkpoint with tied embeddings
    has no ``lm_head.weight`` — the embedding fallback must use the REAL key
    (``embedding_layer.token_embeddings.weight``), not the misspelled one."""
    state = model_state_dict(tiny_model)
    state.pop("lm_head.weight", None)
    assert infer_vocab_size(state) == tiny_config.model.vocab_size


def test_infer_num_layers(tiny_model, tiny_config):
    state = model_state_dict(tiny_model)
    assert infer_num_layers(state) == tiny_config.model.num_layers


def test_loader_refuses_malicious_pickle_without_executing(tmp_path):
    """Regression: ``load_training_checkpoint`` on an
    attacker-controlled ``.pt`` must NOT run arbitrary ``__reduce__`` code.
    The file below would ``os.system``-touch a marker if executed under the
    old ``weights_only=False`` probe; the hardened loader refuses it."""
    marker = tmp_path / "pwned"
    payload = tmp_path / "evil.pt"

    class _Exploit:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    with payload.open("wb") as f:
        pickle.dump(_Exploit(), f)

    with pytest.raises((Exception,)):
        # The probe (weights_only=True) refuses the foreign global; the
        # legacy-payload path must not re-load it with weights_only=False.
        load_training_checkpoint(payload)

    assert not marker.exists(), "malicious pickle executed code during load"


def test_load_training_checkpoint_roundtrip(tmp_path, tiny_model, tiny_config):
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {
            "epoch": 0,
            "loss": 1.0,
            "model_state": model_state_dict(tiny_model),
            "model_config": tiny_config.model.model_dump(),
        },
        ckpt_path,
    )

    checkpoint = load_training_checkpoint(ckpt_path)
    assert checkpoint.model_config["hidden_size"] == tiny_config.model.hidden_size
    assert checkpoint.epoch == 0


def test_load_training_checkpoint_strips_compile_prefix(tmp_path, tiny_model, tiny_config):
    """Legacy checkpoints with torch.compile's ``_orig_mod.`` prefix load fine.

    ``llm train`` compiles the model by default, and checkpoints saved
    before the save-side fix carried ``_orig_mod.*`` keys. The serving
    loader must strip the prefix before ``load_state_dict`` or every
    weight is silently dropped and the served model stays at random init.
    """
    ckpt_path = tmp_path / "model.pt"
    prefixed = {f"_orig_mod.{key}": value for key, value in model_state_dict(tiny_model).items()}
    torch.save(
        {"model_state": prefixed, "model_config": tiny_config.model.model_dump()},
        ckpt_path,
    )

    checkpoint = load_training_checkpoint(ckpt_path)
    assert not any(key.startswith("_orig_mod.") for key in checkpoint.model_state)
    assert checkpoint.model_state["lm_head.weight"] is not None


def test_load_training_checkpoint_v2_split_layout(tmp_path, tiny_model, tiny_config):
    """The serving loader accepts the modern v2 split layout written by
    CheckpointManager — referenced by stem, by sidecar path, or by a
    ``.pt``-suffixed stem (legacy-style path that resolves to the trio)."""
    import logging

    from llm.training.core.checkpoint import CheckpointManager
    from llm.training.core.config import CheckpointConfig

    manager = CheckpointManager(
        CheckpointConfig(checkpoint_dir=str(tmp_path), save_interval=1, keep_last_n=2),
        rank=0,
        logger=logging.getLogger("test-loader"),
    )
    manager.save_checkpoint(
        epoch=0,
        model=tiny_model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        loss=1.5,
        extra_state={"stream_data": {"0": {"line_index": 3}}},
        model_config=tiny_config.model.model_dump(),
    )

    for path in (
        tmp_path / "epoch_1",  # stem (no suffix)
        tmp_path / "epoch_1.safetensors",  # weights sidecar
        tmp_path / "epoch_1.pt",  # legacy-style path, resolves to the trio
    ):
        checkpoint = load_training_checkpoint(path)
        assert checkpoint.model_config["hidden_size"] == tiny_config.model.hidden_size
        assert checkpoint.epoch == 0
        assert checkpoint.loss == 1.5


def test_load_training_checkpoint_missing_raises(tmp_path):
    """A path with neither the legacy nor the v2 layout fails loudly."""
    with pytest.raises(FileNotFoundError):
        load_training_checkpoint(tmp_path / "does-not-exist")


def test_load_quantized_model_blob_roundtrip(tmp_path, tiny_model, tiny_config):
    """The loader accepts the bare quantized-model blob emitted by
    ``llm quantize`` (``torch.save`` of the whole module) and serves it
    directly, preserving the quantized layers and their outputs."""
    from llm.quantization import GPTQConfig, GPTQQuantizedLinear, quantize_model_gptq

    vocab = tiny_config.model.vocab_size
    model_device = str(next(tiny_model.parameters()).device)
    calib = [torch.randint(0, vocab, (2, 16), device=model_device) for _ in range(3)]
    quantized = quantize_model_gptq(
        tiny_model,
        iter(calib),
        GPTQConfig(bits=4, group_size=128),
    )
    quantized.eval()

    ckpt_path = tmp_path / "quantized.pt"
    torch.save(quantized, ckpt_path)

    tokenizer = SimpleCharacterTokenizer(list(string.printable[:vocab]))
    tokenizer_path = tmp_path / "tokenizer.pt"
    torch.save(tokenizer, tokenizer_path)

    config = ServingConfig(
        model_path=str(ckpt_path),
        tokenizer_path=str(tokenizer_path),
        tokenizer_type="simple",
    )
    model, loaded_tokenizer = load_model_and_tokenizer(config)
    model.eval()

    # The quantized layers survive the load — this is the whole point of
    # the blob path (state-dict reconstruction could not recover per-layer
    # group_size / bits from tensor shapes alone).
    assert isinstance(model, type(quantized))
    assert any(isinstance(m, GPTQQuantizedLinear) for m in model.modules())
    assert loaded_tokenizer.decode(loaded_tokenizer.encode("ab")) == "ab"

    # Move loaded model to the same device as the original tiny_model so
    # the forward parity comparison runs on GPU (the loader reads the blob
    # with map_location="cpu" by default).
    model.to(model_device)

    # Forward parity with the direct quantized model (same seed, eval mode).
    ids = torch.randint(0, vocab, (2, 8), device=model_device)
    torch.manual_seed(0)
    expected = quantized(ids)
    torch.manual_seed(0)
    actual = model(ids)
    torch.testing.assert_close(actual, expected)


def test_load_model_and_tokenizer_from_checkpoint(tmp_path, tiny_model, tiny_config):
    tokenizer = SimpleCharacterTokenizer(list(string.printable[: tiny_config.model.vocab_size]))
    tokenizer_path = tmp_path / "tokenizer.pt"
    torch.save(tokenizer, tokenizer_path)

    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state": model_state_dict(tiny_model),
            "model_config": tiny_config.model.model_dump(),
        },
        ckpt_path,
    )

    config = ServingConfig(
        model_path=str(ckpt_path),
        tokenizer_path=str(tokenizer_path),
        tokenizer_type="simple",
    )
    model, loaded_tokenizer = load_model_and_tokenizer(config)

    assert model.lm_head.out_features == tiny_config.model.vocab_size
    assert loaded_tokenizer.decode(loaded_tokenizer.encode("ab")) == "ab"


def test_load_model_requires_tokenizer_path(tmp_path, tiny_model, tiny_config):
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {"model_state": model_state_dict(tiny_model), "model_config": tiny_config.model.model_dump()},
        ckpt_path,
    )

    config = ServingConfig(model_path=str(ckpt_path))
    with pytest.raises(ValueError, match="tokenizer_path is required"):
        load_model_and_tokenizer(config)


def test_dummy_fallback_without_checkpoint():
    config = ServingConfig()
    model, tokenizer = load_model_and_tokenizer(config)
    assert model.lm_head.out_features == tokenizer.vocab_size


def test_compile_model_compiles_on_cpu():
    """``compile_model=True`` must actually compile on a CPU target.

    The loader used to refuse, on the stated grounds that "torch.compile on CPU
    is a slowdown for a tiny model". Measured on this repo it is the opposite at
    every size tried — 1.16x at hidden=32/1 layer, 1.64x at hidden=64/2 layers,
    1.60x at hidden=128/4 layers — so the refusal made the flag a silent no-op
    on every CPU host, which is exactly what the flag exists to avoid.
    """
    config = ServingConfig(compile_model=True, device="cpu", max_seq_len=16)

    model, _tokenizer = load_model_and_tokenizer(config)

    assert getattr(model, "_orig_mod", None) is not None, "CPU target must torch.compile"


def test_compile_mode_reaches_torch_compile(monkeypatch):
    """The configured mode must be forwarded, not silently defaulted."""
    import torch as _torch

    captured: dict = {}

    def _spy(model, **kwargs):
        captured.update(kwargs)
        return model

    monkeypatch.setattr(_torch, "compile", _spy)
    config = ServingConfig(compile_model=True, device="cpu", compile_mode="reduce-overhead")

    import torch.nn as nn

    from llm.serving.loader import _compile_if_requested

    _compile_if_requested(nn.Linear(4, 4), config)

    assert captured.get("mode") == "reduce-overhead"
    assert captured.get("dynamic") is True


@pytest.mark.gpu
def test_compile_model_compiles_and_decodes_on_cuda():
    """on a CUDA target, ``compile_model=True`` wraps the served
    model in torch.compile, and a KV-cache decode loop through the compiled
    model produces a valid token each step (exercises the in-place KV-cache
    path that is the risky part of compiling generation)."""
    from llm.serving.loader import load_model_and_tokenizer

    if not torch.cuda.is_available():
        pytest.skip("需要 GPU")

    from llm.core.kv_cache import create_decoder_kv_caches

    config = ServingConfig(compile_model=True)  # device='auto' -> cuda
    model, tokenizer = load_model_and_tokenizer(config)

    orig_mod = getattr(model, "_orig_mod", None)
    assert orig_mod is not None, "CUDA target must wrap the model in torch.compile"
    from llm.models.decoder import DecoderModel

    assert isinstance(orig_mod, DecoderModel)

    model = model.to("cuda")
    model.eval()
    prompts = torch.tensor([tokenizer.encode("hello world")], device="cuda")
    kv_caches = create_decoder_kv_caches(model, batch_size=1)

    with torch.no_grad():
        logits, kv_caches = model(prompts, kv_caches=kv_caches, use_cache=True)
        next_id = int(logits[0, -1].argmax(-1).item())
        for _ in range(4):
            logits, kv_caches = model(
                torch.tensor([[next_id]], device="cuda"),
                kv_caches=kv_caches,
                use_cache=True,
            )
            next_id = int(logits[0, -1].argmax(-1).item())

    assert 0 <= next_id < tokenizer.vocab_size, "compiled decode must emit a valid token id"


def test_dummy_fallback_tokenizer_has_eos_and_bos():
    """the default serving tokenizer must declare EOS/BOS so
    dummy-model generation can stop.

    The fallback used to be built from ``string.printable`` alone, leaving
    ``eos_token_id``/``bos_token_id`` as ``None``; every generation backend
    treats a ``None`` EOS as "never stop", so demo requests always ran to
    ``max_new_tokens`` (the fix had only covered train/eval).
    """
    config = ServingConfig()
    model, tokenizer = load_model_and_tokenizer(config)
    assert model.lm_head.out_features == tokenizer.vocab_size
    assert tokenizer.eos_token_id is not None, "serving default tokenizer must expose an EOS id so generation can stop"
    assert tokenizer.bos_token_id is not None


def test_config_less_glu_checkpoint_preserved():
    """a config-less legacy checkpoint built with a GLU + RMSNorm
    + learned-PE model must load BIT-IDENTICAL (every tensor preserved).

    Before the fix ``_build_decoder`` hardcoded ``use_glu=False`` /
    ``intermediate_size=None`` and dropped the bias/norm flags, so a GLU
    checkpoint's ``gate_proj`` weights were silenced at random init with only
    a warning — serving a functionally different network."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import _build_decoder

    torch.manual_seed(3)
    src = DecoderModel(
        vocab_size=64,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=256,
        max_seq_len=128,
        attn_impl="mha",
        mlp_impl="mlp",
        use_glu=True,
        use_rope=True,
        norm_first=True,
        norm_impl="rms_norm",
        qkv_bias=False,
        mlp_bias=False,
        lm_head_bias=False,
        pos_encoding_learned=True,
    ).eval()
    sd = src.state_dict()
    assert any("gate_proj" in k for k in sd), "precondition: model must be GLU"
    # The scheme is not recoverable from the weights, so it must be stated;
    # this model was built with use_rope=True.
    model = _build_decoder(serving_config=ServingConfig(use_rope=True), model_config=None, state_dict=sd)
    after = model.state_dict()
    # The whole checkpoint must be preserved (same keys, bit-identical values).
    mism = [k for k in sd if k not in after or not torch.equal(after[k], sd[k])]
    assert not mism, f"config-less GLU checkpoint lost {len(mism)} tensor(s): {mism[:5]}"


def test_config_less_mismatched_architecture_raises():
    """a config-less checkpoint whose weights do NOT cover the
    serving model must FAIL LOUDLY (like hf_loader), never serve random-init
    weights behind a warning-only missing-keys notice."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import _build_decoder

    torch.manual_seed(5)
    src = DecoderModel(
        vocab_size=64,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=256,
        max_seq_len=128,
        attn_impl="mha",
        mlp_impl="mlp",
        use_glu=False,
    ).eval()
    # ServingConfig hidden=128 does not match the checkpoint's 64 -> shape
    # mismatch / uncovered params: must raise, not warning-only.
    with pytest.raises((ValueError, RuntimeError)):
        _build_decoder(
            serving_config=ServingConfig(hidden_size=128, use_rope=False),
            model_config=None,
            state_dict=src.state_dict(),
        )


def test_infer_legacy_architecture_recovers_glu_rmsnorm():
    """the config-less architecture inference must recover GLU /
    intermediate width / RMSNorm / bias flags from the state-dict key naming."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import infer_legacy_architecture

    torch.manual_seed(7)
    m = DecoderModel(
        vocab_size=64,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=256,
        max_seq_len=128,
        attn_impl="mha",
        mlp_impl="mlp",
        use_glu=True,
        norm_impl="rms_norm",
        qkv_bias=False,
        mlp_bias=False,
        lm_head_bias=False,
        pos_encoding_learned=True,
    ).eval()
    arch = infer_legacy_architecture(m.state_dict())
    assert arch["use_glu"] is True
    assert arch["intermediate_size"] == 256
    assert arch["norm_impl"] == "rms_norm"
    assert arch["qkv_bias"] is False
    assert arch["mlp_bias"] is False
    assert arch["lm_head_bias"] is False
    assert arch["pos_encoding_learned"] is True


class TestTheDummyPathForwardsEveryArchitectureKnob:
    """The no-checkpoint fallback must honour the same config fields as the real path.

    ``_create_dummy_model_and_tokenizer`` builds the demo model directly through
    ``ModelFactory`` instead of going through ``_build_decoder`` (the checkpoint
    path). It forwarded ``attn_impl`` / ``mlp_impl`` but NOT ``num_experts`` /
    ``top_k``, so a perfectly valid serving config with ``mlp_impl="moe"``,
    ``num_experts=4``, ``top_k=2`` could never boot the demo model: the factory
    saw the field defaults (0 / 0) and raised
    ``ValueError: num_experts and top_k must be positive for MoE`` — blaming a
    setting the user had actually provided.

    Only the checkpoint path was ever exercised with non-default architecture
    fields, which is why the divergence survived.
    """

    def test_moe_dummy_model_builds_and_generates(self):
        """End-to-end: a MoE demo config must load and produce tokens."""
        from llm.serving.batch_engine import ContinuousBatchingEngine
        from llm.serving.schemas import GenerationRequest

        config = ServingConfig(device="cpu", mlp_impl="moe", num_experts=4, top_k=2)
        model, tokenizer = load_model_and_tokenizer(config)

        mlp = model.transformer_blocks[0].mlp
        assert type(mlp).__name__ == "MoE", (
            f"mlp_impl='moe' produced {type(mlp).__name__}; the dummy path is not "
            "forwarding the MoE fields to ModelFactory"
        )

        engine = ContinuousBatchingEngine.from_serving_config(config, model, tokenizer)
        try:
            out = engine.generate_request(GenerationRequest(prompt="hello world", max_new_tokens=4))
        finally:
            engine.unload_model()
        assert isinstance(out, str)
        assert out.startswith("hello world"), "generation must echo the prompt back"

    def test_the_two_build_paths_agree_on_the_fields_they_forward(self):
        """Static pin: the dummy path and ``_build_decoder`` must overlap.

        Comparing the two call sites as source keeps this honest for fields not
        exercised above — a future knob added to one path only fails here rather
        than waiting for a user with that exact config.
        """
        import pathlib
        import re

        source = (pathlib.Path(__file__).resolve().parents[2] / "src" / "llm" / "serving" / "loader.py").read_text(
            encoding="utf-8"
        )
        calls = re.findall(r"ModelFactory\.build\(\s*\"decoder\",(.*?)\n\s*\)", source, re.DOTALL)
        assert len(calls) == 2, f"expected the dummy and checkpoint builders, found {len(calls)}"

        def kwargs(block: str) -> set[str]:
            return {m.group(1) for m in re.finditer(r"^\s*([a-z_]+)=", block, re.MULTILINE)}

        dummy = next(b for b in calls if "tokenizer.vocab_size" in b)
        checkpoint = next(b for b in calls if "serving_config." in b)

        arch_fields = {
            "hidden_size",
            "num_layers",
            "num_heads",
            "max_seq_len",
            "num_kv_heads",
            "attn_impl",
            "mlp_impl",
            "num_experts",
            "top_k",
        }
        missing_from_dummy = {f for f in arch_fields if f in kwargs(checkpoint) and f not in kwargs(dummy)}
        assert not missing_from_dummy, (
            "the dummy (no-checkpoint) builder drops architecture fields that the checkpoint "
            f"builder forwards: {sorted(missing_from_dummy)}. A config setting them can boot the "
            "real path but fails on the demo path."
        )


# --- the positional scheme must not be guessed -----------------------------
#
# RoPE and ALiBi add no state-dict keys — they change how positions are
# COMPUTED, not what is stored. A config-less checkpoint therefore used to be
# built with the default (no RoPE) and rely on a "missing keys" guard that has
# nothing to catch when nothing is missing: measured, a RoPE checkpoint served
# with use_rope defaulted off produced logits 10.8% away from the trained model,
# with no error and no warning, while the same weights WITH a model_config
# sidecar matched exactly.


def test_a_config_less_checkpoint_without_a_stated_scheme_is_refused():
    """Guessing the scheme silently changes the model, so refuse instead."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import _build_decoder

    torch.manual_seed(0)
    src = DecoderModel(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_seq_len=16,
        use_rope=True,
    ).eval()

    with pytest.raises(ValueError, match="positional encoding cannot be recovered"):
        _build_decoder(serving_config=ServingConfig(), model_config=None, state_dict=src.state_dict())


def test_stating_rope_serves_the_trained_function():
    """With the scheme stated, the config-less path must reproduce the model."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import _build_decoder

    torch.manual_seed(0)
    src = DecoderModel(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_seq_len=16,
        use_rope=True,
        rope_theta=500000.0,
    ).eval()
    sd = src.state_dict()

    rebuilt = _build_decoder(
        serving_config=ServingConfig(
            use_rope=True, rope_theta=500000.0, hidden_size=16, num_heads=2, num_layers=1, max_seq_len=16
        ),
        model_config=None,
        state_dict=sd,
    ).eval()

    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.allclose(src(ids), rebuilt(ids), atol=1e-6)


def test_declaring_both_position_schemes_is_refused():
    with pytest.raises(ValueError, match="mutually exclusive"):
        ServingConfig(use_rope=True, use_alibi=True)


def test_rope_theta_without_use_rope_is_refused():
    """A dangling rope_theta would look configured and do nothing."""
    with pytest.raises(ValueError, match="rope_theta is set but use_rope is not True"):
        ServingConfig(rope_theta=10000.0)


def test_a_checkpoint_with_a_config_sidecar_ignores_the_positional_fields():
    """The sidecar is authoritative; the operator fields exist only for its absence."""
    from llm.serving.loader import _build_decoder

    torch.manual_seed(0)
    from llm.models.decoder import DecoderModel

    src = DecoderModel(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_seq_len=16,
        use_rope=False,
    ).eval()
    sidecar = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_layers": 1,
        "num_heads": 2,
        "intermediate_size": 32,
        "max_seq_len": 16,
        "use_rope": False,
    }

    rebuilt = _build_decoder(serving_config=ServingConfig(), model_config=sidecar, state_dict=src.state_dict())

    assert rebuilt.use_rope is False
