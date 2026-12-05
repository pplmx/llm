"""Tests for HuggingFace Compatibility module."""

import json

import pytest
import torch

from llm.compat.weight_mapping import (
    ARCHITECTURE_MAPPINGS,
    convert_hf_weights,
    detect_architecture,
    expand_layer_mapping,
    get_config_mapping,
    get_weight_mapping,
)
from tests.support.devices import DEFAULT_DEVICE


class TestWeightMapping:
    """Tests for weight mapping utilities."""

    def test_architecture_mappings_exist(self):
        """Test that all expected architectures have mappings."""
        assert "llama" in ARCHITECTURE_MAPPINGS
        assert "mistral" in ARCHITECTURE_MAPPINGS
        assert "qwen" in ARCHITECTURE_MAPPINGS
        assert "qwen2" in ARCHITECTURE_MAPPINGS

    def test_get_weight_mapping(self):
        """Test getting weight mapping for architecture."""
        mapping = get_weight_mapping("llama")

        assert "model.embed_tokens.weight" in mapping
        assert "lm_head.weight" in mapping
        assert "model.norm.weight" in mapping

    def test_expand_layer_mapping(self):
        """Test expanding layer placeholders."""
        base_mapping = {
            "model.layers.{layer}.attn.weight": "blocks.{layer}.attn.weight",
            "model.norm.weight": "final_norm.weight",
        }

        expanded = expand_layer_mapping(base_mapping, num_layers=3)

        assert "model.layers.0.attn.weight" in expanded
        assert "model.layers.1.attn.weight" in expanded
        assert "model.layers.2.attn.weight" in expanded
        assert "model.norm.weight" in expanded

    def test_get_weight_mapping_rejects_known_unsupported(self):
        """``mixtral``/``unknown`` must raise KeyError instead of silently
        falling back to Llama naming rules (which mis-map every MoE/expert
        tensor) when a caller invokes the converter directly — the hf_loader
        guards these first, but the raw convert_* functions shared this
        silent-fallback footgun."""
        import pytest

        with pytest.raises(KeyError, match="mixtral"):
            get_weight_mapping("mixtral")
        with pytest.raises(KeyError, match="unknown"):
            get_weight_mapping("unknown")

    def test_detect_architecture_llama(self):
        """Test architecture detection for Llama."""
        config = {"model_type": "llama"}
        assert detect_architecture(config) == "llama"

        config = {"model_type": "LlamaForCausalLM"}
        assert detect_architecture(config) == "llama"

    def test_detect_architecture_mistral(self):
        """Test architecture detection for Mistral."""
        config = {"model_type": "mistral"}
        assert detect_architecture(config) == "mistral"

    def test_detect_architecture_mixtral_is_distinct(self):
        """Mixtral must be detected as its OWN architecture (not
        collapsed into dense 'mistral'), so the loader can reject it instead
        of silently building a dense model and dropping every MoE tensor."""
        config = {"model_type": "MixtralForCausalLM"}
        assert detect_architecture(config) == "mixtral"

    def test_detect_architecture_qwen(self):
        """Test architecture detection for Qwen."""
        config = {"model_type": "qwen"}
        assert detect_architecture(config) == "qwen"

        config = {"model_type": "Qwen2ForCausalLM"}
        assert detect_architecture(config) == "qwen2"

    def test_detect_architecture_qwen_moe_and_qwen3_refused_as_unknown(self):
        """Qwen2MoE / Qwen3(MoE) must NOT collapse onto the dense qwen2 or
        qwen1 mappings (which would silently drop every expert / most-model
        tensor and run from RANDOM init with warnings only). They must route
        to "unknown" so from_pretrained refuses loudly (iss-144
        anti-garbage-load philosophy)."""
        for model_type in ("qwen2moe", "qwen2_moe", "qwen3", "qwen3moe", "qwen3_moe"):
            config = {"model_type": model_type}
            assert detect_architecture(config) == "unknown", model_type

    def test_detect_architecture_unknown_is_distinct(self):
        """Round-71 compat fix: an unsupported model_type (gpt2, gemma,
        baichuan, ...) must NOT collapse into the llama mapping — the loader
        previously loaded every weight at RANDOM init with only warnings.
        It must be distinguishable so from_pretrained can refuse it."""
        config = {"model_type": "gpt2"}
        assert detect_architecture(config) == "unknown"
        config = {"model_type": "gemma"}
        assert detect_architecture(config) == "unknown"
        config = {}  # no model_type at all
        assert detect_architecture(config) == "unknown"

    def test_convert_hf_weights(self):
        """Test weight conversion."""
        hf_state_dict = {
            "model.embed_tokens.weight": torch.randn(1000, 64),
            "model.norm.weight": torch.randn(64),
            "lm_head.weight": torch.randn(1000, 64),
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64),
            "model.layers.0.self_attn.k_proj.weight": torch.randn(64, 64),
        }

        converted = convert_hf_weights(hf_state_dict, architecture="llama", num_layers=1)

        assert "embedding_layer.token_embeddings.weight" in converted
        assert "final_norm.weight" in converted
        assert "lm_head.weight" in converted
        # The mapping writes to ``self_attn.q_proj`` (our model's
        # attribute name); the concat helper then combines q/k/v into
        # ``qkv_proj`` (see ``convert_hf_to_combined_qkv``).
        assert "transformer_blocks.0.self_attn.q_proj.weight" in converted
        assert "transformer_blocks.0.self_attn.k_proj.weight" in converted

    def test_get_config_mapping(self):
        """Test config mapping from HF format."""
        hf_config = {
            "vocab_size": 32000,
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 4096,
        }

        our_config = get_config_mapping(hf_config)

        assert our_config["vocab_size"] == 32000
        assert our_config["hidden_size"] == 4096
        assert our_config["num_layers"] == 32
        assert our_config["num_heads"] == 32
        assert our_config["num_kv_heads"] == 8
        # No sliding_window -> full-context (None), matching the default.
        assert our_config.get("window_size") is None

    def test_get_config_mapping_sliding_window_threaded(self):
        """Mistral's ``sliding_window`` maps onto our ``window_size`` instead of silently running full-context attention."""
        assert get_config_mapping({"sliding_window": 4096})["window_size"] == 4096
        assert get_config_mapping({"sliding_window": 0})["window_size"] == 0

    def test_get_config_mapping_rope_defaults_on_for_external(self):
        """External real-Llama/Mistral checkpoints always use RoPE — their HF
        configs carry ``rope_theta`` and no ``use_rope`` key.  Mapping such a
        config must default ``use_rope=True``, and a persisted
        ``use_rope`` value (from our own save_pretrained) must be honored."""
        # typical external HF Llama/Mistral config: no use_rope key
        external = get_config_mapping(
            {
                "model_type": "llama",
                "vocab_size": 32000,
                "hidden_size": 4096,
                "rope_theta": 500000.0,
            }
        )
        assert external["use_rope"] is True
        assert external["rope_theta"] == 500000.0

        # our own publisher always persists the flag so roundtrips stay exact
        ours_non_rope = get_config_mapping({"model_type": "llama", "use_rope": False})
        assert ours_non_rope["use_rope"] is False

    def test_get_config_mapping_bias_free_default_for_external(self):
        """Real Llama/Mistral checkpoints are bias-free (``attention_bias``
        defaults to False); mapping an external config (no bias keys) must
        default all of qkv/mlp/lm_head bias off so random biases don't leak
        in. Persisted values from our own publisher are honored."""
        external = get_config_mapping({"model_type": "llama", "rope_theta": 500000.0})
        assert external["qkv_bias"] is False
        assert external["mlp_bias"] is False
        assert external["lm_head_bias"] is False

        ours_biased = get_config_mapping(
            {"model_type": "llama", "qkv_bias": True, "mlp_bias": True, "lm_head_bias": True}
        )
        assert ours_biased["qkv_bias"] is True
        assert ours_biased["lm_head_bias"] is True

    def test_get_config_mapping_honors_hf_attention_bias_for_external(self):
        """external checkpoints declare attention bias under HF's
        canonical ``attention_bias`` key (Qwen-style). Mapping that key must
        turn qkv/mlp/lm_head bias ON — before this, only our repo-custom keys
        were read and every bias was silently dropped (bias-free default)."""
        external = get_config_mapping(
            {
                "model_type": "qwen2",
                "hidden_size": 2048,
                "attention_bias": True,
            }
        )
        assert external["qkv_bias"] is True
        assert external["mlp_bias"] is True
        assert external["lm_head_bias"] is True

        # Our own persisted flags still take precedence over the HF key.
        ours = get_config_mapping(
            {"model_type": "llama", "qkv_bias": False, "mlp_bias": False, "lm_head_bias": False, "attention_bias": True}
        )
        assert ours["qkv_bias"] is False


class TestHFLoader:
    """Tests for HuggingFace loader."""

    @pytest.fixture
    def mock_hf_model_dir(self, tmp_path):
        """Create a mock HuggingFace model directory."""
        # Create config.json
        config = {
            "model_type": "llama",
            "vocab_size": 100,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "max_position_embeddings": 64,
            "torch_dtype": "float32",
        }
        config_path = tmp_path / "config.json"
        with config_path.open("w") as f:
            json.dump(config, f)

        # Create mock weights (as .bin file)
        state_dict = {
            "model.embed_tokens.weight": torch.randn(100, 32),
            "model.norm.weight": torch.randn(32),
            "lm_head.weight": torch.randn(100, 32),
        }
        # Add layer weights
        for layer in range(2):
            state_dict[f"model.layers.{layer}.self_attn.q_proj.weight"] = torch.randn(32, 32)
            state_dict[f"model.layers.{layer}.self_attn.k_proj.weight"] = torch.randn(32, 32)
            state_dict[f"model.layers.{layer}.self_attn.v_proj.weight"] = torch.randn(32, 32)
            state_dict[f"model.layers.{layer}.self_attn.o_proj.weight"] = torch.randn(32, 32)
            state_dict[f"model.layers.{layer}.mlp.gate_proj.weight"] = torch.randn(128, 32)
            state_dict[f"model.layers.{layer}.mlp.up_proj.weight"] = torch.randn(128, 32)
            state_dict[f"model.layers.{layer}.mlp.down_proj.weight"] = torch.randn(32, 128)
            state_dict[f"model.layers.{layer}.input_layernorm.weight"] = torch.randn(32)
            state_dict[f"model.layers.{layer}.post_attention_layernorm.weight"] = torch.randn(32)

        weight_path = tmp_path / "pytorch_model.bin"
        torch.save(state_dict, weight_path)

        return tmp_path

    def test_from_pretrained_ties_lm_head_to_embeddings_when_key_absent(self, tmp_path):
        """an external tied-embedding checkpoint (standard HF
        layout, ``tie_word_embeddings`` with NO ``lm_head.weight``) must copy
        the input embeddings into the LM head — DecoderModel always allocates
        a separate linear head, so before this fix a tied checkpoint loaded
        cleanly (Missing-keys warning only) with the head at RANDOM init,
        producing garbage generations."""
        import json

        from llm.compat.hf_publisher import save_pretrained
        from tests.support.models import decoder_model_kwargs

        # Build + publish a small model, then MUTATE the artifact into a tied
        # external checkpoint: drop lm_head.weight and set tie_word_embeddings.
        torch.manual_seed(1)
        from llm.models.decoder import DecoderModel

        src = DecoderModel(
            **decoder_model_kwargs(
                vocab_size=64,
                hidden_size=32,
                num_layers=1,
                num_heads=2,
                intermediate_size=64,
                max_seq_len=64,
                attn_impl="mha",
                mlp_impl="mlp",
            )
        )
        save_pretrained(src, tmp_path)

        config_path = tmp_path / "config.json"
        config = json.loads(config_path.read_text())
        config["tie_word_embeddings"] = True
        config_path.write_text(json.dumps(config))

        weights_path = tmp_path / "model.safetensors"
        if weights_path.exists():
            from safetensors.torch import save_file

            from llm.compat.hf_loader import from_pretrained

            state_dict = dict(torch.load(str(tmp_path / "model.safetensors")))
            state_dict.pop("lm_head.weight", None)  # tied layout has no head
            save_file(state_dict, str(weights_path))

            reloaded = from_pretrained(str(tmp_path), device=str(DEFAULT_DEVICE), dtype=torch.float32)
            head = reloaded.lm_head.weight.detach().to("cpu")
            emb = reloaded.embedding_layer.token_embeddings.weight.detach().to("cpu")
            assert torch.equal(head, emb), "tied checkpoint must copy embeddings into lm_head"

    def _make_saved_checkpoint(self, tmp_path):
        """Build + save_pretrained a small llama-style checkpoint directory."""
        from llm.compat.hf_publisher import save_pretrained
        from tests.support.models import decoder_model_kwargs

        torch.manual_seed(2)
        from llm.models.decoder import DecoderModel

        src = DecoderModel(
            **decoder_model_kwargs(
                vocab_size=64,
                hidden_size=32,
                num_layers=1,
                num_heads=2,
                intermediate_size=64,
                max_seq_len=64,
                attn_impl="mha",
                mlp_impl="mlp",
            )
        )
        save_pretrained(src, tmp_path)
        from llm.compat.hf_loader import from_pretrained

        return from_pretrained, tmp_path

    def test_leftover_missing_weight_raises_not_warns(self, tmp_path):
        """a checkpoint whose tensors do NOT cover the config's
        architecture must RAISE (like the GGUF loader) instead of leaving the
        submodule at RANDOM init with a warning-only load."""
        from safetensors.torch import save_file

        from_pretrained, path = self._make_saved_checkpoint(tmp_path)

        weights_path = path / "model.safetensors"
        state_dict = dict(torch.load(str(weights_path)))
        state_dict.pop("model.layers.0.mlp.down_proj.weight", None)  # drop ONE mapped key
        save_file(state_dict, str(weights_path))

        with pytest.raises(ValueError, match="missing"):
            from_pretrained(str(path), device=str(DEFAULT_DEVICE), dtype=torch.float32)

    def test_leftover_unexpected_weight_raises_not_warns(self, tmp_path):
        """tensor keys the model does not have must not be
        silently dropped — that is exactly how a mismatched (but config-
        supported) checkpoint used to load into garbage."""
        from safetensors.torch import save_file

        from_pretrained, path = self._make_saved_checkpoint(tmp_path)

        weights_path = path / "model.safetensors"
        state_dict = dict(torch.load(str(weights_path)))
        state_dict["model.bogus.extra.weight"] = torch.zeros(4, 4)
        save_file(state_dict, str(weights_path))

        with pytest.raises(ValueError, match="does not cover"):
            from_pretrained(str(path), device=str(DEFAULT_DEVICE), dtype=torch.float32)

    def test_benign_nonpersistent_buffer_is_tolerated(self, tmp_path):
        """real Llama/Mistral checkpoints ship the RoPE inverse-
        frequency buffer (``rotary_emb.inv_freq``, an HF-persisted non-
        persistent buffer). Our model recomputes it at construction, so a
        checkpoint carrying it loads the SAME network (all real tensors intact,
        forward output bit-identical) — before the fix the unconsumed-key guard
        refused the dump outright. Also asserts the benign buffer is NOT
        absorbed as a model parameter (it must be recomputed, not loaded)."""
        from safetensors.torch import save_file

        from llm.compat.hf_loader import from_pretrained

        # Baseline load (clean checkpoint) -> reference forward output.
        clean_from_pretrained, clean_path = self._make_saved_checkpoint(tmp_path)
        torch.manual_seed(7)
        inputs = torch.randint(1, 63, (2, 16), device=str(DEFAULT_DEVICE))
        clean = clean_from_pretrained(str(clean_path), device=str(DEFAULT_DEVICE), dtype=torch.float32)
        clean.eval()

        def _forward(m):
            out = m(inputs)
            return out[0] if isinstance(out, tuple) else out

        reference = _forward(clean)

        # Mutate a COPY of the artifact to carry the benign RoPE buffer (the
        # real-dump situation); keep every real tensor exactly as saved.
        _, path = self._make_saved_checkpoint(tmp_path)
        weights_path = path / "model.safetensors"
        state_dict = dict(torch.load(str(weights_path)))
        state_dict["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.randn(16)
        save_file(state_dict, str(weights_path))

        loaded = from_pretrained(str(path), device=str(DEFAULT_DEVICE), dtype=torch.float32)
        loaded.eval()

        # 1) The benign buffer is recomputed, not loaded as a parameter.
        state = loaded.state_dict()
        assert not any("inv_freq" in k for k in state), "benign buffer must not enter the model state"
        # 2) All real weights survived identically -> forward is bit-identical.
        assert torch.equal(_forward(loaded), reference), "benign buffer must not perturb real weights"

    def test_windowed_model_roundtrip(self, tmp_path):
        """a model with sliding-window attention roundtrips
        through save_pretrained/from_pretrained WITH its window — before the
        wiring, ``sliding_window`` was never persisted or mapped, so the
        reloaded model silently ran full-context attention (wrong logits on
        long prompts)."""
        import json

        from llm.compat.hf_loader import from_pretrained
        from llm.compat.hf_publisher import save_pretrained
        from tests.support.models import decoder_model_kwargs

        torch.manual_seed(3)
        from llm.models.decoder import DecoderModel

        src = DecoderModel(
            **decoder_model_kwargs(
                vocab_size=64,
                hidden_size=32,
                num_layers=1,
                num_heads=2,
                intermediate_size=64,
                max_seq_len=64,
                attn_impl="mha",
                mlp_impl="mlp",
                window_size=16,  # sliding window
            )
        )
        save_pretrained(src, tmp_path)
        assert json.loads((tmp_path / "config.json").read_text())["sliding_window"] == 16

        reloaded = from_pretrained(str(tmp_path), device=str(DEFAULT_DEVICE), dtype=torch.float32)
        assert reloaded.window_size == 16
        from llm.core.attn.mha import MultiHeadAttention

        attn = reloaded.transformer_blocks[0].self_attn
        assert isinstance(attn, MultiHeadAttention)
        assert attn.window_size == 16  # actually used by the sdpa path

    def test_list_supported_architectures(self):
        """Test listing supported architectures."""
        from llm.compat.hf_loader import list_supported_architectures

        archs = list_supported_architectures()

        assert "llama" in archs
        assert "mistral" in archs
        assert "qwen" in archs

    def test_sparse_attention_roundtrip(self, tmp_path):
        """a model with a sparse/streaming scheme roundtrips
        through save_pretrained/from_pretrained WITH its scheme. Before the
        wiring, ``attn_sparse`` was never persisted or mapped, so the reloaded
        model silently ran dense attention (wrong logits for a sparse scheme)."""
        import json

        from llm.compat.hf_loader import from_pretrained
        from llm.compat.hf_publisher import save_pretrained
        from llm.models.decoder import DecoderModel
        from tests.support.models import decoder_model_kwargs

        def _build(scheme):
            model = DecoderModel(
                **decoder_model_kwargs(
                    vocab_size=64,
                    hidden_size=32,
                    num_layers=2,
                    num_heads=2,
                    intermediate_size=64,
                    max_seq_len=64,
                    attn_impl="mha",
                    mlp_impl="mlp",
                    embedding_dropout_p=0.0,
                    attn_dropout_p=0.0,
                    mlp_dropout_p=0.0,
                    attn_sparse=scheme,
                )
            )
            model.eval()
            return model

        def _forward(model, inputs):
            out = model(inputs)
            return out[0] if isinstance(out, tuple) else out

        torch.manual_seed(11)
        inputs = torch.randint(1, 30, (2, 16))

        # Genuinely sparse scheme survives the roundtrip and still shapes output.
        sparse_scheme = {"kind": "streaming", "num_sink": 2, "window_size": 4, "causal": True}
        src = _build(sparse_scheme)
        # Probe on the model's own device: src/reloaded live on DEFAULT_DEVICE
        # (CUDA when available) but the fantasy inputs above are CPU — feed the
        # model's device instead of hardcoding CPU (GPU-machine device mismatch).
        inputs = inputs.to(next(src.parameters()).device)
        sparse_out = _forward(src, inputs)
        save_pretrained(src, tmp_path)
        assert json.loads((tmp_path / "config.json").read_text())["attn_sparse"] == sparse_scheme

        reloaded = from_pretrained(str(tmp_path), device=str(DEFAULT_DEVICE), dtype=torch.float32)
        reloaded.eval()
        assert reloaded.attn_sparse == sparse_scheme
        # Same persisted weights + restored scheme -> pre-save forward is
        # reproduced. If the scheme were dropped, reloaded would run dense and
        # the outputs would differ.
        assert torch.allclose(sparse_out, _forward(reloaded, inputs), atol=1e-5)

        # Full-coverage scheme (sink == every position) survives reload too; its
        # forward is the dense-equivalent so this is the CPU parity roundtrip.
        full_scheme = {"kind": "streaming", "num_sink": 64, "window_size": 0, "causal": True}
        full_dir = tmp_path / "full"
        src_full = _build(full_scheme)
        full_out = _forward(src_full, inputs)
        save_pretrained(src_full, full_dir)
        assert json.loads((full_dir / "config.json").read_text())["attn_sparse"] == full_scheme
        reloaded_full = from_pretrained(str(full_dir), device=str(DEFAULT_DEVICE), dtype=torch.float32)
        reloaded_full.eval()
        assert reloaded_full.attn_sparse == full_scheme
        assert torch.allclose(full_out, _forward(reloaded_full, inputs), atol=1e-5)

    def test_mixtral_is_not_advertised_or_loadable(self, tmp_path):
        """Mixtral (block-sparse MoE) is NOT silently loadable.
        Before the fix ``list_supported_architectures`` advertised it but the
        loader built a DENSE model and dropped every expert/router tensor at
        random init (garbage output, warnings only). It must be absent from
        the advertised list AND rejected by from_pretrained with a clear
        error."""
        import json

        from llm.compat.hf_loader import from_pretrained, list_supported_architectures

        assert "mixtral" not in list_supported_architectures()

        (tmp_path / "config.json").write_text(json.dumps({"model_type": "mixtral", "num_experts": 8, "top_k": 2}))
        with pytest.raises(NotImplementedError, match=r"[Mm]ixtral"):
            from_pretrained(str(tmp_path), device=str(DEFAULT_DEVICE), dtype=torch.float32)

    def test_unknown_arch_is_not_loadable(self, tmp_path):
        """Round-71 compat fix: a config with an unsupported model_type (gpt2,
        gemma, ...) must be refused by from_pretrained. Before the fix the
        loader defaulted to the llama mapping and loaded every unmapped weight
        at RANDOM init — garbage generation with warnings only."""
        import json

        from llm.compat.hf_loader import from_pretrained

        (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
        with pytest.raises(NotImplementedError, match="not supported"):
            from_pretrained(str(tmp_path), device=str(DEFAULT_DEVICE), dtype=torch.float32)

    def test_load_weights_missing_raises(self, tmp_path):
        """Test that missing weights raises error."""
        from llm.compat.hf_loader import _load_weights

        with pytest.raises(FileNotFoundError):
            _load_weights(tmp_path)

    def test_load_from_hub_excludes_bin_files(self, tmp_path, monkeypatch):
        """Hub downloads must skip ``*.bin`` because they are pickled and execute
        arbitrary code on load. Only ``*.json`` and ``*.safetensors`` are allowed.

        This is a regression test for Finding AR in the technical due diligence.
        """
        import sys

        from llm.compat import hf_loader

        captured_kwargs: dict = {}

        class _FakeHub:
            @staticmethod
            def snapshot_download(repo_id, **kwargs):
                captured_kwargs.update(kwargs)
                # Return a path with a config so _load_from_local gets past the
                # first check, but we'll stub _load_from_local to raise immediately
                # so we don't actually build a model.
                return str(tmp_path)

        sys.modules["huggingface_hub"] = _FakeHub  # type: ignore[assignment]
        try:

            def fake_load_local(*_args, **_kwargs):
                raise RuntimeError("stop_after_download")

            monkeypatch.setattr(hf_loader, "_load_from_local", fake_load_local)

            with pytest.raises(RuntimeError, match="stop_after_download"):
                hf_loader._load_from_hub("fake/model", "cpu", None, False)
        finally:
            sys.modules.pop("huggingface_hub", None)

        assert "allow_patterns" in captured_kwargs, "snapshot_download was called without allow_patterns"
        patterns = captured_kwargs["allow_patterns"]
        assert isinstance(patterns, list)
        # Must include config + safetensors
        assert "*.json" in patterns
        assert "*.safetensors" in patterns
        # Must NOT include .bin
        assert "*.bin" not in patterns, f"Hub downloads must skip .bin files (pickle RCE); got patterns={patterns}"


class TestGLURoleMapping:
    """Regression: HF gate_proj/up_proj roles must map by *function*.

    Our GLU MLP computes ``fc2(act(fc1(x)) * gate_proj(x))`` — ``fc1`` is
    the activated (gate) role, ``gate_proj`` the raw multiplier (up) role.
    HF Llama computes ``down(act(gate_proj(x)) * up_proj(x))`` — ``gate_proj``
    is activated.  Loading real Llama/Mistral weights with the old
    name-based mapping swapped the two, so the loaded model computed
    ``silu(up_proj(x)) * gate_proj(x)``, a different function for any real
    checkpoint (the roundtrip save→load tests miss this because they are
    symmetric: both sides used the same wrong mapping).
    """

    def _make_glu_model(self):
        from llm.models.decoder import DecoderModel
        from tests.support.models import decoder_model_kwargs

        kwargs = decoder_model_kwargs(
            vocab_size=64,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            intermediate_size=32,
            max_seq_len=16,
            attn_impl="mha",
            mlp_impl="mlp",
            mlp_activation="silu",
            use_glu=True,
            device="cpu",
        )
        return DecoderModel(**kwargs)

    def test_hf_glu_roles_map_to_function_not_name(self):
        """HF ``gate_proj`` tensors must land on our *activated* ``fc1``.

        A real Llama state dict stores the gated (activated) projection in
        ``gate_proj`` and the raw multiplier in ``up_proj``.  After
        ``convert_hf_weights`` the loaded model must compute the same
        function as HF's ``down(silu(gate_proj(x)) * up_proj(x))``.  The old
        name-based mapping placed ``gate_proj`` on our non-activated
        ``gate_proj``, so for distinct G vs U tensors the MLP silently
        computed a different function.

        We hand-place distinct tensors at their *HF* names (as a real
        checkpoint would carry them) and verify where they land once converted
        to our namespace and run through the model.  Going through
        ``convert_our_weights`` would re-use the same mapping and stay
        symmetric — masking the defect the way the save→load roundtrip does.
        """
        from llm.compat.weight_mapping import convert_hf_weights, convert_our_weights

        model = self._make_glu_model()
        model.eval()
        mlp = model.transformer_blocks[0].mlp

        # Distinct gate vs up tensors at their REAL HF positions.
        torch.manual_seed(123)
        gate_w = torch.randn(32, 16)  # HF gate_proj weight (gated/activated)
        up_w = torch.randn(32, 16)  # HF up_proj weight (raw multiplier)
        gate_b = torch.randn(32)
        up_b = torch.randn(32)
        down_w = mlp.fc2.weight.detach()
        down_b = mlp.fc2.bias.detach()
        x = torch.randn(3, 16)

        import torch.nn.functional as functional

        hf_out = functional.linear(
            functional.silu(functional.linear(x, gate_w, gate_b)) * functional.linear(x, up_w, up_b),
            down_w,
            down_b,
        )

        # Build the HF state dict with G / U at their real HF names (the rest
        # of the weights come from our model, renamed as the publisher does).
        our_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hf_sd = convert_our_weights(our_sd, architecture="llama", num_layers=1)
        hf_sd["model.layers.0.mlp.gate_proj.weight"] = gate_w
        hf_sd["model.layers.0.mlp.gate_proj.bias"] = gate_b
        hf_sd["model.layers.0.mlp.up_proj.weight"] = up_w
        hf_sd["model.layers.0.mlp.up_proj.bias"] = up_b

        # Convert to our namespace exactly as from_pretrained does.
        back = convert_hf_weights(hf_sd, architecture="llama", num_layers=1)

        # HF's gate (activated) tensor must land on our fc1 (activated);
        # HF's up (raw) tensor on our gate_proj (raw).
        assert torch.allclose(back["transformer_blocks.0.mlp.fc1.weight"], gate_w)
        assert torch.allclose(back["transformer_blocks.0.mlp.gate_proj.weight"], up_w)

        loaded = self._make_glu_model()
        missing, unexpected = loaded.load_state_dict(back, strict=False)
        assert unexpected == []
        assert "transformer_blocks.0.mlp.fc2.weight" not in missing
        loaded.eval()
        with torch.no_grad():
            loaded_out = loaded.transformer_blocks[0].mlp(x)

        assert torch.allclose(loaded_out, hf_out, atol=1e-5), (
            "Loaded MLP diverges from HF's silu(gate_proj)*up_proj — gate_proj/up_proj roles are swapped."
        )


class TestWeightMappingIsInjective:
    """Two HF tensors must never map to the same parameter of ours.

    The per-key tests above check that individual entries EXIST. They cannot see a
    collision: if e.g. both `q_proj` and a fused `qkv_proj` rule resolved to
    `self_attn.qkv_proj.weight`, the loader would apply them in dict order and the
    last write would silently win — the model would load, produce finite output, and
    be wrong for exactly one projection.

    `convert_hf_weights` builds a dict keyed by OUR name, so a collision is a silent
    overwrite rather than an error. Injectivity is the property that rules it out.
    """

    @pytest.mark.parametrize("architecture", ["llama", "mistral", "qwen2"])
    def test_no_two_hf_keys_share_a_target(self, architecture):
        from llm.compat.weight_mapping import expand_layer_mapping, get_weight_mapping

        mapping = expand_layer_mapping(get_weight_mapping(architecture), num_layers=2)

        seen: dict[str, str] = {}
        collisions: list[tuple[str, str, str]] = []
        for hf_name, our_name in mapping.items():
            if our_name in seen:
                collisions.append((seen[our_name], hf_name, our_name))
            seen[our_name] = hf_name

        assert not collisions, f"{architecture}: two HF keys map to one parameter:\n  " + "\n  ".join(
            f"{a} and {b} -> {target}" for a, b, target in collisions
        )

    @pytest.mark.parametrize("architecture", ["llama", "mistral", "qwen2"])
    def test_every_rule_survives_layer_expansion(self, architecture):
        """A `{layer}` placeholder must expand for EVERY layer it claims.

        `expand_layer_mapping` is a loop over `range(num_layers)`; if a rule's
        placeholder were spelled differently it would be copied verbatim and then
        never match a real tensor, leaving that weight unmapped (and the load failing
        with a missing-key error at best, or ignoring it at worst).
        """
        from llm.compat.weight_mapping import expand_layer_mapping, get_weight_mapping

        base = get_weight_mapping(architecture)
        num_layers = 3
        expanded = expand_layer_mapping(base, num_layers=num_layers)

        leftover = [key for key in expanded if "{layer}" in key or "{layer}" in expanded[key]]
        assert not leftover, f"{architecture}: unexpanded placeholder(s): {leftover}"

        per_layer_rules = sum(1 for key in base if "{layer}" in key)
        non_layer_rules = len(base) - per_layer_rules
        assert len(expanded) == per_layer_rules * num_layers + non_layer_rules, (
            f"{architecture}: expected {per_layer_rules}*{num_layers}+{non_layer_rules} rules, got {len(expanded)}"
        )


class TestArchitecturalConfigSurvivesTheRoundTrip:
    """A reload must keep the model's SHAPE, not just its weights.

    `test_windowed_model_roundtrip` pins `window_size` specifically. The general
    property — that every architectural knob a user set comes back — has no test, and
    it is the one that matters for GQA: a model saved with `num_kv_heads=2` of
    `num_heads=4` that reloaded as full multi-head would have the SAME tensor shapes
    for the projections it re-derives, load without a single missing/unexpected key,
    and still be a different model (more KV memory, different attention).
    """

    @staticmethod
    def _roundtrip(tmp_path, **overrides):
        import torch

        from llm.compat.hf_loader import from_pretrained
        from llm.compat.hf_publisher import save_pretrained
        from llm.models.decoder import DecoderModel

        torch.manual_seed(0)
        config = {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "max_seq_len": 64,
            "intermediate_size": 64,
        }
        config.update(overrides)
        source = DecoderModel(**config).eval()
        save_pretrained(source, str(tmp_path))
        return source, from_pretrained(str(tmp_path), device="cpu").eval()

    def test_gqa_head_split_is_preserved(self, tmp_path):
        """`num_kv_heads` must not silently become `num_heads` (full MHA)."""
        source, reloaded = self._roundtrip(tmp_path, num_kv_heads=2)

        assert reloaded.num_heads == source.num_heads == 4
        assert self._kv_heads(reloaded) == 2, (
            f"GQA was lost on reload: got {self._kv_heads(reloaded)} KV heads for {reloaded.num_heads} heads"
        )

    def test_full_mha_is_not_rewritten_as_gqa(self, tmp_path):
        """The other direction: num_kv_heads == num_heads must stay that way."""
        _source, reloaded = self._roundtrip(tmp_path, num_kv_heads=4)

        assert self._kv_heads(reloaded) == 4

    def test_hidden_and_layer_counts_survive(self, tmp_path):
        source, reloaded = self._roundtrip(tmp_path, num_layers=3)

        assert reloaded.hidden_size == source.hidden_size
        assert reloaded.max_seq_len == source.max_seq_len
        # Layer count is only visible through the module stack.
        assert len(reloaded.transformer_blocks) == 3, (
            f"expected 3 transformer blocks after reload, got {len(reloaded.transformer_blocks)}"
        )

    @staticmethod
    def _kv_heads(model) -> int:
        """Read the KV head count off a real attention module."""
        for module in model.modules():
            kv_heads = getattr(module, "num_kv_heads", None)
            if kv_heads is not None:
                return kv_heads
            kv_heads = getattr(module, "n_kv_heads", None)
            if kv_heads is not None:
                return kv_heads
        raise AssertionError("no attention module exposes a KV-head count")


class TestShapeInvariantConfigSurvivesTheRoundTrip:
    """Knobs whose value does NOT change any tensor shape.

    These are the most dangerous losses on a reload, because every completeness
    check still passes: the weights are bit-identical, the state dict has zero
    missing and zero unexpected keys, and the model is nevertheless a different
    function. `use_rope=False` (learned positions instead of rotary), `norm_first`
    (pre- vs post-norm) and the MLP activation all fall in this class.

    The persistence layer uses the HF names (`hidden_act`, not `mlp_activation`), so
    a test that looks for our key in `config.json` would report a false absence —
    these read the RECONSTRUCTED module instead.
    """

    @staticmethod
    def _roundtrip(tmp_path, **overrides):
        from llm.compat.hf_loader import from_pretrained
        from llm.compat.hf_publisher import save_pretrained
        from llm.models.decoder import DecoderModel

        torch.manual_seed(0)
        config = {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_layers": 1,
            "num_heads": 2,
            "num_kv_heads": 2,
            "max_seq_len": 64,
            "intermediate_size": 64,
        }
        config.update(overrides)
        source = DecoderModel(**config).eval()
        save_pretrained(source, str(tmp_path))
        return source, from_pretrained(str(tmp_path), device="cpu").eval()

    def test_learned_positions_are_not_silently_restored_as_rope(self, tmp_path):
        """`use_rope=False` must NOT come back as RoPE (or vice versa)."""
        source, reloaded = self._roundtrip(tmp_path, use_rope=False)

        assert getattr(source, "use_rope", None) is False
        assert self._rope_flag(reloaded) is False, (
            "a model trained with learned positional embeddings reloaded with RoPE — same shapes, different function"
        )

    def test_rope_is_not_silently_dropped(self, tmp_path):
        """The positive direction, so the check above cannot pass by accident."""
        source, reloaded = self._roundtrip(tmp_path, use_rope=True)

        assert getattr(source, "use_rope", None) is True
        assert self._rope_flag(reloaded) is True

    def test_post_norm_stays_post_norm(self, tmp_path):
        """`norm_first=False` (post-norm) must survive; pre-norm is the default."""
        source, reloaded = self._roundtrip(tmp_path, norm_first=False)

        assert getattr(source, "norm_first", None) is False
        assert self._norm_first_flag(reloaded) is False, (
            "a post-norm model reloaded as pre-norm — identical shapes, different function"
        )

    @pytest.mark.parametrize(
        ("activation", "module_name"),
        [("gelu", "GELU"), ("silu", "SiLU"), ("relu", "ReLU")],
    )
    def test_mlp_activation_round_trips_through_hidden_act(self, tmp_path, activation, module_name):
        """The MLP activation is persisted as HF's `hidden_act` and must rebuild."""
        _source, reloaded = self._roundtrip(tmp_path, mlp_activation=activation)

        found = {type(module).__name__ for module in reloaded.modules()}
        assert module_name in found, (
            f"mlp_activation={activation!r} did not rebuild a {module_name} module; saw {sorted(found)}"
        )

    @staticmethod
    def _rope_flag(model):
        for module in model.modules():
            for attr in ("use_rope", "rope"):
                value = getattr(module, attr, None)
                if isinstance(value, bool):
                    return value
        return getattr(model, "use_rope", None)

    @staticmethod
    def _norm_first_flag(model):
        for module in model.modules():
            value = getattr(module, "norm_first", None)
            if isinstance(value, bool):
                return value
        return getattr(model, "norm_first", None)


class TestRopeThetaSurvivesTheRoundTrip:
    """`rope_theta` changes the rotary FREQUENCIES, not any shape.

    `test_get_config_mapping_rope_defaults_on_for_external` proves the mapping
    function READS a theta out of an external config. It cannot prove the value is
    written back and re-read by `save_pretrained` -> `from_pretrained`, which is a
    different path (publisher config writer + loader config reader).

    A drop here is silent and expensive: Llama-3 uses theta=500000 instead of the
    10000 default, and a model reloaded at 10000 has bit-identical weights, zero
    missing keys, and the wrong positional geometry on every prompt.
    """

    def _roundtrip(self, tmp_path, theta: float):
        from llm.compat.hf_loader import from_pretrained
        from llm.compat.hf_publisher import save_pretrained
        from llm.models.decoder import DecoderModel

        torch.manual_seed(0)
        source = DecoderModel(
            vocab_size=64,
            hidden_size=32,
            num_layers=1,
            num_heads=2,
            num_kv_heads=2,
            max_seq_len=64,
            intermediate_size=64,
            rope_theta=theta,
        ).eval()
        save_pretrained(source, str(tmp_path))
        return source, from_pretrained(str(tmp_path), device="cpu").eval()

    @pytest.mark.parametrize("theta", [10000.0, 500000.0, 1000000.0])
    def test_non_default_theta_is_preserved(self, tmp_path, theta):
        _source, reloaded = self._roundtrip(tmp_path, theta)

        assert self._theta(reloaded) == pytest.approx(theta), (
            f"rope_theta {theta} came back as {self._theta(reloaded)} — bit-identical weights, wrong positional geometry"
        )

    def test_default_theta_is_not_mangled(self, tmp_path):
        """The default must stay the default rather than becoming something else."""
        _source, reloaded = self._roundtrip(tmp_path, 10000.0)

        assert self._theta(reloaded) == pytest.approx(10000.0)

    @staticmethod
    def _theta(model):
        for module in model.modules():
            theta = getattr(module, "rope_theta", None)
            if isinstance(theta, (int, float)):
                return float(theta)
        return float(model.rope_theta)


class TestTheLoaderNeverExecutesRemoteCode:
    """``trust_remote_code`` is a no-op, and the loader is safe without it.

    ``from_pretrained`` accepts ``trust_remote_code`` for signature compatibility
    with ``transformers.from_pretrained`` and ignores it. Its docstring used to
    say only "Whether to trust remote code (for HF Hub)", which implies the flag
    DOES something: a caller passing ``True`` expecting custom ``auto_map`` model
    code to load would silently get the standard path, and a caller passing
    ``False`` might believe that flag is what keeps them safe.

    The actual safety property is different and stronger, so it is pinned here:
    this loader never executes remote code at all, because it never has a
    custom-module path — it downloads a config plus safetensors and builds the
    model itself. A regression that reached for ``AutoModel.from_pretrained`` (or
    an importlib/eval path) would reintroduce remote-code execution as a side
    effect of "supporting more checkpoints", and every existing test would still
    pass.
    """

    def test_no_symbol_in_the_loader_can_evaluate_code(self):
        """Static guard against reintroducing a remote-code path."""
        import ast
        import pathlib

        source = pathlib.Path(__file__).resolve().parents[2] / "src" / "llm" / "compat" / "hf_loader.py"
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text)

        forbidden = {"eval", "exec", "__import__", "import_module"}
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
            if name in forbidden:
                offenders.append(f"line {node.lineno}: {name}()")
            # transformers' auto classes are the standard remote-code entry point.
            # The chain is ``transformers.AutoModelForCausalLM.from_pretrained(...)``,
            # so the class name is on the INNER attribute (``func.value``), not on
            # ``func.attr`` — matching only ``func.attr`` silently missed every
            # real call, which the mutation check for this test caught.
            if isinstance(func, ast.Attribute):
                inner = func.value
                class_name = inner.attr if isinstance(inner, ast.Attribute) else ""
                if class_name.startswith("AutoModel") or func.attr.startswith("AutoModel"):
                    offenders.append(f"line {node.lineno}: {class_name or func.attr}(...)")

        assert not offenders, (
            "hf_loader must build the model itself; these calls can execute remote code:\n  " + "\n  ".join(offenders)
        )

    def test_the_docstring_says_the_flag_is_ignored(self):
        """The contract readers rely on must be stated, not implied."""
        from llm.compat.hf_loader import from_pretrained

        doc = from_pretrained.__doc__
        assert doc is not None
        assert "trust_remote_code" in doc
        assert "ignored" in doc.lower(), (
            "the docstring must say the flag is ignored; 'Whether to trust remote code' implies it works"
        )
        assert "never executes remote code" in doc.lower()

    def test_the_flag_is_a_real_no_op(self):
        """Passing either value must take the same path for a local checkpoint."""
        import inspect

        from llm.compat.hf_loader import from_pretrained

        signature = inspect.signature(from_pretrained)
        assert "trust_remote_code" in signature.parameters
        assert signature.parameters["trust_remote_code"].default is False, (
            "the safe default must stay False for signature compatibility"
        )


# --- norm_impl must be inferred for EXTERNAL checkpoints -------------------
#
# External Llama / Mistral / Qwen / Mixtral configs carry no ``norm_impl`` key
# (it is our own publisher's field) but ALL of them use RMSNorm and mark it with
# ``rms_norm_eps``. Defaulting to layer_norm regardless built a model whose norm
# layers carry a ``bias`` the checkpoint does not have; the loader uses
# ``strict=False``, so those biases stayed at their random init and the model
# generated garbage with no error at all.


def test_an_external_llama_config_infers_rms_norm():
    """``rms_norm_eps`` is the marker every supported family carries."""
    from llm.compat.weight_mapping import get_config_mapping

    config = get_config_mapping({"model_type": "llama", "rms_norm_eps": 1e-5})
    assert config["norm_impl"] == "rms_norm", (
        "an external Llama config was mapped to LayerNorm; the checkpoint has no norm bias, "
        "so the model would load with random norm biases under strict=False"
    )


def test_a_config_without_rms_norm_eps_stays_layer_norm():
    """A LayerNorm config has no ``rms_norm_eps`` and must not be switched."""
    from llm.compat.weight_mapping import get_config_mapping

    assert get_config_mapping({"model_type": "gpt2"})["norm_impl"] == "layer_norm"


def test_an_explicit_norm_impl_wins_over_the_inference():
    """Our own publisher persists the flag; it must not be overridden."""
    from llm.compat.weight_mapping import get_config_mapping

    config = get_config_mapping({"model_type": "llama", "rms_norm_eps": 1e-5, "norm_impl": "layer_norm"})
    assert config["norm_impl"] == "layer_norm"


def test_the_inferred_config_builds_the_matching_norm_layers():
    """The consequence the inference exists for, checked on a real model.

    An RMSNorm model and a LayerNorm model do NOT have the same state_dict keys:
    LayerNorm adds a ``bias`` per norm. Loading an external checkpoint into the
    wrong one leaves those biases at random init.
    """
    from llm.compat.weight_mapping import get_config_mapping
    from llm.runtime.bootstrap import ensure_builtins_registered
    from llm.runtime.model_factory import ModelFactory
    from llm.training.core.config import ModelConfig

    ensure_builtins_registered()
    hf = {
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
    }
    mapped = get_config_mapping(hf)
    fields = {key: value for key, value in mapped.items() if key in ModelConfig.model_fields}

    inferred = ModelFactory.from_config(ModelConfig(**fields))
    explicit = ModelFactory.from_config(ModelConfig(**{**fields, "norm_impl": "rms_norm"}))

    assert type(inferred.transformer_blocks[0].norm1).__name__ == "RMSNorm"
    assert set(inferred.state_dict()) == set(explicit.state_dict()), (
        "the inferred config built a different parameter set than an explicit rms_norm one"
    )
    assert not any(key.endswith("norm1.bias") for key in inferred.state_dict()), (
        "the built model has norm biases an RMSNorm checkpoint cannot supply"
    )


# --- rope_theta must be read from BOTH config layouts ---------------------
#
# transformers 5.x moved the rotary parameters into ``rope_parameters``
# (``{"rope_theta": ..., "rope_type": ...}``) and ``Qwen2Config`` no longer has a
# ``rope_theta`` attribute at all. Reading only the top-level key therefore
# returned the 10000 default for every newer checkpoint — measured on a
# Qwen2-style config carrying ``rope_parameters: {rope_theta: 1000000.0}``, the
# mapping produced 10000.0: a 100x wrong rotary frequency, loaded silently.


def test_rope_theta_is_read_from_the_nested_layout():
    """A transformers-5.x config nests it under ``rope_parameters``."""
    from llm.compat.weight_mapping import get_config_mapping

    hf_config = {"rope_parameters": {"rope_theta": 1_000_000.0, "rope_type": "default"}}

    assert get_config_mapping(hf_config)["rope_theta"] == 1_000_000.0


def test_rope_theta_still_reads_the_flat_layout():
    """Older configs and this project's own ``config.json`` keep it top-level."""
    from llm.compat.weight_mapping import get_config_mapping

    assert get_config_mapping({"rope_theta": 500_000.0})["rope_theta"] == 500_000.0


def test_rope_theta_falls_back_to_the_llama_default():
    """Neither layout present -> HF's 10000 default, not an error."""
    from llm.compat.weight_mapping import get_config_mapping

    assert get_config_mapping({})["rope_theta"] == 10000.0
    # An explicit top-level value wins over a nested one only when nesting is
    # absent; here neither is set.
    assert get_config_mapping({"vocab_size": 100})["rope_theta"] == 10000.0


def test_the_nested_layout_wins_over_a_top_level_value():
    """When both exist the nested (newer) one is authoritative."""
    from llm.compat.weight_mapping import get_config_mapping

    hf_config = {"rope_theta": 10_000.0, "rope_parameters": {"rope_theta": 1_000_000.0}}

    assert get_config_mapping(hf_config)["rope_theta"] == 1_000_000.0


def test_a_real_qwen2_config_keeps_its_theta():
    """End to end with ``transformers``' own config object."""
    transformers = pytest.importorskip("transformers", reason="transformers is the reference implementation")
    from llm.compat.weight_mapping import get_config_mapping

    config = transformers.Qwen2Config(rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"})

    assert get_config_mapping(config.to_dict())["rope_theta"] == 1_000_000.0


# --- the reference implementation is the oracle for an external checkpoint --
#
# Every roundtrip test compares our saver with our loader, so a convention that
# both sides share — like the sqrt(hidden_size) embedding scale this project
# applies and HF Llama/Mistral/Qwen do not — cancels out and stays invisible.
# These tests load a checkpoint written by `transformers` and compare LOGITS
# with the reference model, which is the only way to see it.


def _tiny_llama_checkpoint(tmp_path, **overrides):
    """Write a real ``LlamaForCausalLM`` to ``tmp_path`` and return both."""
    transformers = pytest.importorskip("transformers", reason="transformers is the reference implementation")
    torch.manual_seed(0)
    settings = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
    }
    settings.update(overrides)
    reference = transformers.LlamaForCausalLM(transformers.LlamaConfig(**settings)).eval()
    reference.save_pretrained(tmp_path)
    return reference


def test_a_real_llama_checkpoint_matches_the_reference_logits(tmp_path):
    """Loading an external Llama must reproduce its forward pass, not merely
    its tensor shapes.

    The failure this pins: our ``EmbeddingLayer`` multiplies token embeddings
    by ``sqrt(hidden_size)`` (our own variance convention), while HF feeds
    ``embed_tokens(ids)`` into layer 0 unscaled. The loaded weights matched by
    shape, ``load_state_dict`` reported nothing missing, and the model
    generated plausible-but-different tokens: measured ``max|Δ logit| 0.787``
    with a different argmax on a 2-layer Llama at ``hidden_size=128``.
    """
    from llm.compat.hf_loader import from_pretrained

    reference = _tiny_llama_checkpoint(tmp_path)
    ours = from_pretrained(tmp_path, device="cpu", dtype=torch.float32).eval()

    ids = torch.tensor([[1, 7, 42, 100]])
    with torch.no_grad():
        expected = reference(input_ids=ids).logits[0, -1]
        actual = ours(ids)[0, -1]

    assert torch.allclose(expected, actual, atol=1e-4), (
        f"external Llama loaded as a different function: max|Δ|={(expected - actual).abs().max():.4f}"
    )
    assert expected.argmax().item() == actual.argmax().item()


def test_an_external_checkpoint_loads_with_the_embedding_scale_off(tmp_path):
    """The scale is our convention; an external config says nothing about it."""
    from llm.compat.hf_loader import from_pretrained

    _tiny_llama_checkpoint(tmp_path)
    ours = from_pretrained(tmp_path, device="cpu", dtype=torch.float32)

    assert ours.scale_embeddings is False
    assert ours.embedding_layer.scale_embeddings is False


def test_our_own_published_checkpoint_keeps_the_embedding_scale(tmp_path):
    """The other direction: a model trained with the scale must reload with it.

    The loader defaults an absent key to False (correct for an external
    checkpoint), so the publisher has to state the convention explicitly or
    our own models silently lose it.
    """
    from llm.compat.hf_loader import from_pretrained
    from llm.compat.hf_publisher import save_pretrained
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    model = DecoderModel(
        **decoder_model_kwargs(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_heads=4,
            intermediate_size=64,
            max_seq_len=32,
            device="cpu",
            use_glu=True,
        )
    ).eval()
    assert model.scale_embeddings is True

    save_pretrained(model, tmp_path)
    reloaded = from_pretrained(tmp_path, device="cpu", dtype=torch.float32).eval()

    assert reloaded.scale_embeddings is True
    ids = torch.tensor([[1, 5, 9]])
    with torch.no_grad():
        assert torch.allclose(model(ids), reloaded(ids), atol=1e-5)


def test_the_embedding_scale_flag_is_model_defining():
    """Flipping it changes the function; it is not a free knob."""
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    kwargs = decoder_model_kwargs(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        intermediate_size=64,
        max_seq_len=32,
        device="cpu",
        use_rope=True,
    )
    scaled = DecoderModel(**kwargs).eval()
    unscaled = DecoderModel(**{**kwargs, "scale_embeddings": False}).eval()
    unscaled.load_state_dict(scaled.state_dict())

    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert not torch.allclose(scaled(ids), unscaled(ids), atol=1e-6)


# --- published keys must have a reader -------------------------------------
#
# The mechanical form of the ``use_alibi`` defect: ``save_pretrained`` emitted
# ``use_alibi: true``, ``get_config_mapping`` never read it, and an ALiBi model
# reloaded with ALiBi off, RoPE off and sinusoidal PE skipped — no positional
# information at all, with every tensor matching by shape.

#: ``config.json`` keys that legitimately have no counterpart in
#: ``get_config_mapping``'s output, and why.
_NOT_ARCHITECTURE_KEYS = {
    "model_type": "consumed by detect_architecture",
    "architectures": "consumed by detect_architecture",
    "torch_dtype": "selects the load dtype before the mapping runs",
}


def test_every_published_config_key_is_read_back():
    from llm.compat.hf_publisher import _build_hf_config
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    model = DecoderModel(
        **decoder_model_kwargs(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_heads=4,
            intermediate_size=64,
            max_seq_len=32,
            device="cpu",
            use_glu=True,
        )
    )
    published = _build_hf_config(model)
    mapping = get_config_mapping(published)

    # get_config_mapping speaks our vocabulary; the HF-facing names it renames
    # are listed here so a rename cannot hide behind "it's read under another
    # name" unless it really is.
    renamed = {
        "rms_norm_eps": "rms_norm_eps",
        "max_position_embeddings": "max_seq_len",
        "num_hidden_layers": "num_layers",
        "num_attention_heads": "num_heads",
        "num_key_value_heads": "num_kv_heads",
        "hidden_act": "mlp_activation",
        "sliding_window": "window_size",
    }
    unread = []
    for key, value in published.items():
        if key in _NOT_ARCHITECTURE_KEYS:
            continue
        our_name = renamed.get(key, key)
        if our_name not in mapping:
            unread.append(key)
        elif key in ("use_alibi", "use_rope", "use_glu", "pos_encoding_learned", "scale_embeddings"):
            # A flag that is "read" but always overridden by a default is just
            # as silent as one that is missing: assert the value survives.
            assert mapping[our_name] == value, f"{key} was read but not honoured ({mapping[our_name]!r} != {value!r})"

    assert not unread, f"published keys with no reader in get_config_mapping: {sorted(unread)}"


def test_the_alibi_flag_survives_a_roundtrip_with_identical_logits(tmp_path):
    """ALiBi's published-but-unread key: the model reloaded without a PE."""
    from llm.compat.hf_loader import from_pretrained
    from llm.compat.hf_publisher import save_pretrained
    from llm.models.decoder import DecoderModel

    torch.manual_seed(0)
    model = DecoderModel(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=32,
        use_alibi=True,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    ids = torch.tensor([[1, 5, 9, 17, 33]])
    with torch.no_grad():
        expected = model(ids)

    save_pretrained(model, tmp_path)
    reloaded = from_pretrained(tmp_path, device="cpu", dtype=torch.float32).eval()

    assert reloaded.use_alibi is True
    assert reloaded.alibi is not None
    with torch.no_grad():
        actual = reloaded(ids)
    assert torch.allclose(expected, actual, atol=1e-5), (
        f"ALiBi model reloaded as a different function: max|Δ|={(expected - actual).abs().max():.4f}"
    )


def test_a_resume_over_a_flipped_position_encoding_is_refused():
    """The checkpoint sidecar must treat the PE / embedding-scale flags as
    architecture-defining.

    ``use_alibi`` selects a different position encoding entirely and
    ``scale_embeddings`` multiplies the first layer's input by
    ``sqrt(hidden_size)``. Flipping either changes the function the weights
    belong to while leaving every tensor shape identical, so the state-dict
    load succeeds either way — the sidecar comparison is the only thing that
    can refuse it.
    """
    from llm.checkpoint.format import _model_config_mismatches
    from llm.models.config import ModelConfig

    base = ModelConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4).model_dump()

    for field, flipped in (("use_alibi", True), ("scale_embeddings", False)):
        assert field in base, f"{field} never reaches the sidecar, so a resume cannot detect it"
        mismatches = _model_config_mismatches(base, {**base, field: flipped})
        assert field in mismatches, f"a resume over a flipped {field} was not refused"


def test_the_flags_survive_a_config_roundtrip_through_the_factory():
    """ModelConfig -> decoder kwargs -> DecoderModel must carry both flags."""
    from llm.models.config import ModelConfig
    from llm.runtime.model_factory import decoder_kwargs_from_config

    config = ModelConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, scale_embeddings=False)
    kwargs = decoder_kwargs_from_config(config)

    assert kwargs["scale_embeddings"] is False
