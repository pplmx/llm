"""Tests for :mod:`llm.compat.model_card` and its publishing integration.

A model card is metadata plus prose; both halves can be wrong in ways nothing
else notices. These tests pin the three properties that matter:

1. The front matter is **parseable by the Hub's own parser**
   (``huggingface_hub.ModelCard``) and carries the fields the Hub indexes on.
   Our reader and our writer would agree even on a malformed block, so the
   official parse is the real contract.
2. The prose reports facts that **match the saved ``config.json``** — a card
   describing an architecture the weights do not have is worse than no card.
3. ``save_pretrained`` writes the card by default and can be told not to,
   and ``push_to_hub`` actually uploads it.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml

from llm.compat.hf_publisher import (
    HF_HUB_AVAILABLE,
    SAFETENSORS_AVAILABLE,
    _default_card_for_repo,
    build_model_card,
    push_to_hub,
    save_pretrained,
)
from llm.compat.model_card import (
    DEFAULT_TASK_TAG,
    LIBRARY_NAME,
    MODEL_CARD_FILENAME,
    ModelCardData,
    write_model_card,
)
from tests.support.models import decoder_model_kwargs

pytestmark = pytest.mark.skipif(not SAFETENSORS_AVAILABLE, reason="safetensors not installed")

#: A minimal config payload, shaped like ``_build_hf_config``'s output.
_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 4096,
    "hidden_size": 256,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "intermediate_size": 1024,
    "max_position_embeddings": 512,
    "torch_dtype": "bfloat16",
    "attn_impl": "mha",
    "norm_impl": "rms_norm",
    "hidden_act": "silu",
    "use_glu": True,
    "use_rope": True,
    "rope_theta": 500000.0,
    "use_alibi": False,
    "pos_encoding_learned": False,
}


def _make_small_decoder():
    from llm.models.decoder import DecoderModel

    kwargs = decoder_model_kwargs(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        intermediate_size=64,
        max_seq_len=32,
        attn_impl="mha",
        mlp_impl="mlp",
        device="cpu",
        use_glu=True,
    )
    return DecoderModel(**kwargs)


def _parse_front_matter(text: str) -> dict:
    """Split a rendered card into front matter + body and parse both.

    Deliberately independent of :class:`ModelCardData`: it re-derives the split
    from the text, so a renderer that forgot the closing ``---`` fails here
    instead of round-tripping through its own assumption.
    """
    assert text.startswith("---\n"), "a card must open with the front-matter fence"
    _, front, body = text.split("---\n", 2)
    return {"meta": yaml.safe_load(front), "body": body}


# --- front matter ----------------------------------------------------------


def test_front_matter_is_well_formed_and_defaults():
    card = ModelCardData.from_model_config(_CONFIG)
    meta = _parse_front_matter(card.render())["meta"]

    assert meta["license"] == "apache-2.0"
    assert meta["library_name"] == LIBRARY_NAME
    assert meta["language"] == ["en"]
    assert meta["tags"] == [DEFAULT_TASK_TAG, LIBRARY_NAME]
    # Unset facts are omitted rather than invented.
    assert "datasets" not in meta
    assert "base_model" not in meta


def test_front_matter_carries_caller_supplied_facts():
    card = ModelCardData.from_model_config(
        _CONFIG,
        model_name="acme/tiny-lm",
        license="mit",
        language=("en", "zh"),
        tags=("lora", "sft"),
        datasets=("tatsu-lab/alpaca",),
        base_model="acme/base-lm",
    )
    meta = _parse_front_matter(card.render())["meta"]

    assert meta["license"] == "mit"
    assert meta["language"] == ["en", "zh"]
    assert meta["datasets"] == ["tatsu-lab/alpaca"]
    assert meta["base_model"] == "acme/base-lm"
    # Built-in tags lead, caller tags follow, nothing repeats.
    assert meta["tags"] == [DEFAULT_TASK_TAG, LIBRARY_NAME, "lora", "sft"]


def test_a_caller_tag_that_repeats_a_builtin_appears_once():
    card = ModelCardData.from_model_config(_CONFIG, tags=(LIBRARY_NAME, LIBRARY_NAME, "custom"))
    assert card.hub_tags() == [DEFAULT_TASK_TAG, LIBRARY_NAME, "custom"]


def test_empty_language_omits_the_field_instead_of_claiming_one():
    """A language nobody verified must not be silently reported as English."""
    card = ModelCardData.from_model_config(_CONFIG, language=())
    meta = _parse_front_matter(card.render())["meta"]
    assert "language" not in meta


# --- prose -----------------------------------------------------------------


def test_prose_reports_the_config_it_was_given():
    card = ModelCardData.from_model_config(_CONFIG)
    body = _parse_front_matter(card.render())["body"]

    for expected in (
        "| Hidden size | 256 |",
        "| Layers | 6 |",
        "| Attention heads | 8 |",
        "| Key/value heads | 2 |",
        "| MLP width | 1,024 |",
        "| Vocabulary size | 4,096 |",
        "| Context length | 512 |",
        "| Weight dtype | bfloat16 |",
        "| Normalization | rms_norm |",
        "| MLP activation | silu (gated) |",
        "RoPE (theta=500000)",
    ):
        assert expected in body, f"missing {expected!r} in card body"


def test_prose_follows_a_non_gated_mlp_and_uniform_head_count():
    config = dict(_CONFIG, use_glu=False, num_key_value_heads=8)
    body = _parse_front_matter(ModelCardData.from_model_config(config).render())["body"]
    assert "silu (ungated)" in body
    assert "| Key/value heads | 8 |" in body


def test_parameter_counts_are_shown_and_trainable_hidden_when_equal():
    card = ModelCardData.from_model_config(_CONFIG, total_parameters=12345, trainable_parameters=12345)
    body = _parse_front_matter(card.render())["body"]
    assert "| Total parameters | 12,345 |" in body
    # Equal counts are the un-PEFT case; repeating the number says nothing.
    assert "Trainable parameters" not in body


def test_parameter_counts_report_a_trainable_subset():
    card = ModelCardData.from_model_config(_CONFIG, total_parameters=12345, trainable_parameters=99)
    body = _parse_front_matter(card.render())["body"]
    assert "| Total parameters | 12,345 |" in body
    assert "| Trainable parameters | 99 |" in body


def test_training_summary_renders_as_rows_and_pipes_do_not_break_the_table():
    card = ModelCardData.from_model_config(
        _CONFIG,
        training_summary={"steps": 1000, "final loss": 1.23456, "note": "a|b"},
    )
    body = _parse_front_matter(card.render())["body"]
    assert "| steps | 1000 |" in body
    assert "| final loss | 1.23456 |" in body
    assert r"| note | a\|b |" in body, "a pipe in a value must be escaped, or the row splits"


def test_an_empty_training_summary_says_so():
    body = _parse_front_matter(ModelCardData.from_model_config(_CONFIG).render())["body"]
    assert "Training hyperparameters were not recorded" in body


def test_the_limitations_section_cannot_be_turned_off():
    """Overstating what the weights are is the failure mode a card exists to prevent."""
    body = _parse_front_matter(ModelCardData.from_model_config(_CONFIG).render())["body"]
    assert "## Limitations" in body
    # The prose is hard-wrapped, so compare on whitespace-collapsed text.
    flat = " ".join(body.split())
    assert "not transformers' `LlamaDecoderLayer`" in flat
    assert "`.eval()`" in flat


def test_position_encoding_label_tracks_the_flags():
    alibi = ModelCardData.from_model_config(dict(_CONFIG, use_rope=False, use_alibi=True))
    assert "ALiBi" in _parse_front_matter(alibi.render())["body"]

    learned = ModelCardData.from_model_config(dict(_CONFIG, use_rope=False, pos_encoding_learned=True))
    assert "learned absolute embeddings" in _parse_front_matter(learned.render())["body"]

    sinusoidal = ModelCardData.from_model_config(dict(_CONFIG, use_rope=False, pos_encoding_learned=False))
    assert "sinusoidal absolute embeddings" in _parse_front_matter(sinusoidal.render())["body"]


def test_sliding_window_and_sparse_scheme_appear_only_when_set():
    plain = _parse_front_matter(ModelCardData.from_model_config(_CONFIG).render())["body"]
    assert "Sliding window" not in plain
    assert "Sparse attention" not in plain

    windowed = ModelCardData.from_model_config(dict(_CONFIG, sliding_window=4096))
    assert "| Sliding window | 4,096 |" in _parse_front_matter(windowed.render())["body"]

    sparse = ModelCardData.from_model_config(dict(_CONFIG, attn_sparse={"kind": "sink_window", "window": 512}))
    assert "| Sparse attention | kind=sink_window, window=512 |" in _parse_front_matter(sparse.render())["body"]


def test_a_malformed_config_degrades_instead_of_raising():
    """The card must never be the thing that breaks publishing."""
    card = ModelCardData.from_model_config({"hidden_size": None, "architectures": []})
    body = _parse_front_matter(card.render())["body"]
    assert "| Hidden size | unknown |" in body
    assert "LlamaForCausalLM" in body


def test_an_empty_model_name_or_license_is_refused():
    with pytest.raises(ValueError, match="model_name"):
        ModelCardData(model_name="  ")
    with pytest.raises(ValueError, match="license"):
        ModelCardData(license="")


# --- the Hub's own parser is the contract ----------------------------------


def test_the_hub_parser_reads_the_rendered_card(tmp_path: Path):
    """Cross-check against ``huggingface_hub.ModelCard`` — our own YAML load
    would agree with any block we emitted, including a malformed one."""
    hub = pytest.importorskip("huggingface_hub", reason="huggingface_hub is the reference card parser")

    card = ModelCardData.from_model_config(
        _CONFIG,
        model_name="acme/tiny-lm",
        license="mit",
        language=("en", "zh"),
        tags=("lora",),
        datasets=("tatsu-lab/alpaca",),
        base_model="acme/base-lm",
    )
    path = write_model_card(card, tmp_path)
    parsed = hub.ModelCard.load(str(path))

    assert parsed.data.license == "mit"
    assert parsed.data.language == ["en", "zh"]
    assert parsed.data.tags == [DEFAULT_TASK_TAG, LIBRARY_NAME, "lora"]
    assert parsed.data.datasets == ["tatsu-lab/alpaca"]
    assert parsed.data.base_model == "acme/base-lm"
    assert parsed.data.library_name == LIBRARY_NAME
    assert "# acme/tiny-lm" in parsed.text


# --- save_pretrained integration -------------------------------------------


def test_save_pretrained_writes_the_card_by_default(tmp_path: Path):
    model = _make_small_decoder()
    save_pretrained(model, tmp_path)

    card_path = tmp_path / MODEL_CARD_FILENAME
    assert card_path.exists(), "a saved model directory must be publishable as-is"

    meta = _parse_front_matter(card_path.read_text(encoding="utf-8"))["meta"]
    assert meta["library_name"] == LIBRARY_NAME


def test_the_default_card_matches_the_written_config(tmp_path: Path):
    """The card and ``config.json`` are rendered from one payload, so a
    disagreement means a fact was hardcoded somewhere."""
    model = _make_small_decoder()
    save_pretrained(model, tmp_path)

    config = json.loads((tmp_path / "config.json").read_text())
    body = _parse_front_matter((tmp_path / MODEL_CARD_FILENAME).read_text(encoding="utf-8"))["body"]

    assert f"| Hidden size | {config['hidden_size']} |" in body
    assert f"| Layers | {config['num_hidden_layers']} |" in body
    assert f"| Vocabulary size | {config['vocab_size']} |" in body
    assert f"| Context length | {config['max_position_embeddings']} |" in body


def test_the_default_card_counts_the_real_parameters(tmp_path: Path):
    model = _make_small_decoder()
    expected_total, expected_trainable = _counts(model)
    save_pretrained(model, tmp_path)

    body = _parse_front_matter((tmp_path / MODEL_CARD_FILENAME).read_text(encoding="utf-8"))["body"]
    assert f"| Total parameters | {expected_total:,} |" in body
    assert expected_trainable == expected_total


def test_write_card_false_writes_only_weights_and_config(tmp_path: Path):
    model = _make_small_decoder()
    save_pretrained(model, tmp_path, write_card=False)

    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "model.safetensors").exists()
    assert not (tmp_path / MODEL_CARD_FILENAME).exists()


def test_a_custom_card_reaches_disk_verbatim(tmp_path: Path):
    model = _make_small_decoder()
    card = ModelCardData.from_model_config(_CONFIG, model_name="my-run", license="cc-by-4.0")
    save_pretrained(model, tmp_path, model_card=card)

    text = (tmp_path / MODEL_CARD_FILENAME).read_text(encoding="utf-8")
    assert text == card.render()


def test_the_card_does_not_change_the_roundtrip_contract(tmp_path: Path):
    """Adding a README must not perturb the weights or the config the loader reads."""
    from llm.compat.hf_loader import from_pretrained

    model = _make_small_decoder()
    model.eval()
    save_pretrained(model, tmp_path)
    reloaded = from_pretrained(tmp_path, device="cpu", dtype=torch.float32)
    reloaded.eval()

    torch.manual_seed(0)
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        original = model(input_ids=ids).detach()
        loaded = reloaded(input_ids=ids).detach()
    assert torch.allclose(original, loaded, atol=1e-5)


# --- helpers ---------------------------------------------------------------


def _counts(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def test_build_model_card_uses_live_counts_and_the_saved_config():
    model = _make_small_decoder()
    card = build_model_card(model)
    total, _ = _counts(model)

    assert card.total_parameters == total
    # The architecture facts come from the same payload save_pretrained writes.
    assert card.hidden_size == model.hidden_size
    assert card.num_layers == len(model.transformer_blocks)
    assert card.vocab_size == model.embedding_layer.token_embeddings.num_embeddings


def test_build_model_card_forwards_publishing_fields():
    model = _make_small_decoder()
    card = build_model_card(
        model,
        model_name="my-llm",
        license="mit",
        language=("zh",),
        datasets=("acme/corpus",),
        training_summary={"steps": 10},
    )

    assert card.model_name == "my-llm"
    assert card.license == "mit"
    assert card.language == ("zh",)
    assert card.datasets == ("acme/corpus",)
    assert card.training_summary == {"steps": 10}
    # A derived field cannot be overridden into disagreeing with the config.
    with pytest.raises(TypeError):
        build_model_card(model, hidden_size=1)


def test_default_card_titles_itself_after_the_repo_name():
    model = _make_small_decoder()
    card = _default_card_for_repo(model, "acme/tiny-lm")
    assert card.model_name == "tiny-lm"
    assert "# tiny-lm" in card.render()

    # A repo id without a namespace is used whole.
    assert _default_card_for_repo(model, "tiny-lm").model_name == "tiny-lm"


# --- push_to_hub integration -----------------------------------------------


@pytest.mark.skipif(not HF_HUB_AVAILABLE, reason="huggingface_hub not installed")
def test_push_to_hub_uploads_the_card_and_titles_it_after_the_repo(tmp_path: Path):
    model = _make_small_decoder()
    save_dir = tmp_path / "stage"
    fake_api = MagicMock()

    class _FakeHfHub:
        HfApi = MagicMock(return_value=fake_api)

    with patch.dict("sys.modules", {"huggingface_hub": _FakeHfHub()}):
        push_to_hub(model, repo_id="test-org/test-model", save_directory=save_dir)

    card_path = save_dir / MODEL_CARD_FILENAME
    assert card_path.exists(), "the uploaded folder must contain the card"
    assert "# test-model" in card_path.read_text(encoding="utf-8")
    # The upload is a folder upload, so the card travels with it.
    assert Path(fake_api.upload_folder.call_args.kwargs["folder_path"]) == save_dir


@pytest.mark.skipif(not HF_HUB_AVAILABLE, reason="huggingface_hub not installed")
def test_push_to_hub_honours_write_card_false(tmp_path: Path):
    model = _make_small_decoder()
    save_dir = tmp_path / "stage"
    fake_api = MagicMock()

    class _FakeHfHub:
        HfApi = MagicMock(return_value=fake_api)

    with patch.dict("sys.modules", {"huggingface_hub": _FakeHfHub()}):
        push_to_hub(model, repo_id="test-org/test-model", save_directory=save_dir, write_card=False)

    assert not (save_dir / MODEL_CARD_FILENAME).exists()
    fake_api.upload_folder.assert_called_once()
